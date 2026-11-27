"""metrics.py - the numbers we compare the brains on, recorded during a run.

    rec = EpisodeMetrics(sim, driver)       # driver = planner.Driver (or None for the placeholder)
    ... after every sim.step(): rec.step()
    row = rec.finish(info)                  # one dict of numbers for this run

Safety      collisions with people / cars, minimum gap, near misses, minimum time-to-collision
Efficiency  success (goal, no collision), time to goal, path length, time standing still
Comfort     hard-braking events, strongest braking, steering jerk
Decisions   correct action for each scripted person, reaction distance
Prediction  ADE / FDE: how far the brain's predictions were from where people really went
            (the same check for every brain: the reactive brain "predicts" people stay put)
"""
import math

import numpy as np

import config


GRADED = ("swerve_left", "swerve_right", "stop")


def is_correct(c):
    """Did the car handle this scripted person as planned? True / False, or None if not graded (P5).
    The planned action, without touching them. With GRADE_CLEARED_STRAIGHT, a person who WALKS ACROSS
    (behaviour "cross") and is already out of the car's way when it gets there may also be passed
    straight - swerving for someone who has gone is not needed ("cleared": sideways distance minus
    both half-widths > PED_MARGIN at that moment)."""
    if c.get("expected") not in GRADED:
        return None
    if float(c.get("min_gap", 0)) <= 0:
        return False
    if c.get("action") == c["expected"]:
        return True
    cleared = c.get("cleared") in (True, 1, "1", "True", "true")
    return bool(getattr(config, "GRADE_CLEARED_STRAIGHT", False) and c["expected"] in ("swerve_left", "swerve_right")
                and c.get("behaviour") == "cross" and c.get("action") == "straight" and cleared)


def action_text(c):
    """what the car did, for reports: 'straight (already crossed)' when that was fine"""
    a = str(c.get("action"))
    if a == "straight" and c.get("action") != c.get("expected") and is_correct(c):
        return "straight (already crossed)"
    return a


# ---------------- the ONE definition of "gap", "contact" and "near miss" ----------------
def surface_gap(footprint, x, y, radius):
    """Gap (m) between the car's SURFACE and a person's SURFACE - not between centres.
    The car is a row of circles `footprint` [(cx, cy, r), ...]; the person is a circle
    (x, y, radius). Gap < 0 means they overlap (a contact)."""
    return min(math.hypot(cx - x, cy - y) - cr for cx, cy, cr in footprint) - radius


def count_contacts_and_near_misses(gaps, near=None, rearm=None):
    """Replay ONE person's gap series (one value per 0.1 s step, None = farther than 15 m,
    not checked) -> (contacts, near_misses).
    contact   : the gap goes below 0 (counted once until they separate again)
    near miss : the gap goes below NEAR_MISS_DIST without touching (counted once, and only
                counted again after the gap has opened past NEAR_MISS_DIST + NEAR_MISS_REARM)
    EpisodeMetrics.step() applies exactly this rule live; check_run_dataset.py replays it
    on the saved logs."""
    near = config.NEAR_MISS_DIST if near is None else near
    rearm = config.NEAR_MISS_REARM if rearm is None else rearm
    touching = is_near = False
    contacts = misses = 0
    for g in gaps:
        if g is None:
            continue
        if g < 0:
            if not touching:
                contacts += 1
                touching = True
        else:
            touching = False
            if g < near:
                if not is_near:
                    misses += 1
                    is_near = True
            elif g > near + rearm:
                is_near = False
    return contacts, misses


class EpisodeMetrics:
    def __init__(self, sim, driver=None):
        self.sim, self.driver = sim, driver
        dt = config.CONTROL_DT
        self.dt = dt
        self.prev_speed = 0.0
        self.prev_heading = sim.robot.heading
        self.prev_yaw_rate = 0.0
        self.prev_gap = {}
        self.touching = set()
        self.near = set()
        self.ped_collisions = 0
        self.contacts_moving = 0           # contacts unless the car had stood still (<= 0.1 m/s) for the whole second before -
        self._speeds = []                  #   those are people walking into a standing car (the simulated people do not avoid it)
        self.near_misses = 0
        self.min_ttc = math.inf
        self.hard_brakes = 0
        self._braking = False
        self.max_decel = 0.0
        self.jerk_sum, self.jerk_n = 0.0, 0
        self.time_stopped = 0.0
        self.vehicle_collisions = 0
        self._veh_touch = False
        self.reaction = {}                 # crosser id -> gap (m) when the car first reacted to them
        self.crosser_ids = {log["ped_id"]: log["name"] for log in sim.crosser_log}
        self.preds = []                    # (t0, Prediction) samples for ADE/FDE
        self.actual = {}                   # ped id -> list of (t, x, y)
        self._k = 0

    def step(self):
        sim, dt = self.sim, self.dt
        r = sim.robot
        speed = math.hypot(r.vx, r.vy)
        # comfort
        if sim.done:                                  # the run is over (the car is parked)
            return
        acc = (speed - self.prev_speed) / dt
        if acc < -config.HARD_BRAKE and not self._braking:
            self.hard_brakes += 1
        self._braking = acc < -config.HARD_BRAKE
        self.max_decel = max(self.max_decel, -acc)
        if speed > 0.3 and self.prev_speed > 0.3:
            yaw_rate = ((r.heading - self.prev_heading + math.pi) % (2 * math.pi) - math.pi) / dt
            self.jerk_sum += abs(yaw_rate - self.prev_yaw_rate) / dt
            self.jerk_n += 1
            self.prev_yaw_rate = yaw_rate
        self.prev_heading = r.heading
        if speed < 0.1 and not sim.done:
            self.time_stopped += dt
        self.prev_speed = speed
        self._speeds = (self._speeds + [speed])[-(int(round(1.0 / dt)) + 1):]
        # safety: gaps to people, near misses, time to collision
        foot = r.footprint()
        for ped in sim.peds:
            if abs(ped.x - r.x) > 15 or abs(ped.y - r.y) > 15:
                self.prev_gap.pop(ped.ped_id, None)
                continue
            gap = surface_gap(foot, ped.x, ped.y, ped.radius)
            pid = ped.ped_id
            if gap < 0:
                if pid not in self.touching:
                    self.ped_collisions += 1
                    self.contacts_moving += int(max(self._speeds) > 0.1)
                    self.touching.add(pid)
            else:
                self.touching.discard(pid)
                if gap < config.NEAR_MISS_DIST:
                    if pid not in self.near:
                        self.near_misses += 1
                        self.near.add(pid)
                elif gap > config.NEAR_MISS_DIST + config.NEAR_MISS_REARM:
                    self.near.discard(pid)
            prev = self.prev_gap.get(pid)
            if prev is not None and gap > 0 and speed > 0.3:
                rate = (gap - prev) / dt
                if rate < -0.1:
                    self.min_ttc = min(self.min_ttc, gap / -rate)
            self.prev_gap[pid] = gap
        # safety: other cars
        touch = sim.min_vehicle_gap < 0 and self._veh_gap_now(foot) < 0
        if touch and not self._veh_touch:
            self.vehicle_collisions += 1
        self._veh_touch = touch
        # decisions: when did the car first react to each scripted person?
        drv = self.driver
        if drv is not None:
            pid = self._true_id(drv.planner.reacting_to)
            if pid in self.crosser_ids and pid not in self.reaction:
                ped = next(p for p in sim.peds if p.ped_id == pid)
                self.reaction[pid] = min(math.hypot(cx - ped.x, cy - ped.y) - cr for cx, cy, cr in foot)
            # prediction quality: sample the brain's predictions twice a second
            if self._k % 5 == 0:
                for pr in drv.predictions:
                    if math.hypot(pr.xy[0][0] - r.x, pr.xy[0][1] - r.y) < 20:
                        self.preds.append((sim.t, pr, self._true_id(pr.id)))
        for ped in sim.peds:
            if abs(ped.x - r.x) < 35 and abs(ped.y - r.y) < 35:
                self.actual.setdefault(ped.ped_id, []).append((sim.t, ped.x, ped.y))
        self._k += 1

    def _true_id(self, track_id):
        """the real person a track follows: the same id with simulator positions; with the camera +
        YOLO the tracker's own ids, mapped by yolo_perception (evaluation only, the car never sees it)"""
        per = getattr(self.driver, "perception", None) if self.driver is not None else None
        truth = getattr(per, "truth", None)
        if truth is None or track_id is None:
            return track_id
        return truth.get(track_id)

    def _veh_gap_now(self, foot):
        if not self.sim.traffic:
            return math.inf
        best = math.inf
        for v in self.sim.traffic.vehicles:
            if v.active and abs(v.x - self.sim.robot.x) < 12 and abs(v.y - self.sim.robot.y) < 12:
                for ax, ay, ar in foot:
                    for bx, by, br in v.circles():
                        best = min(best, math.hypot(ax - bx, ay - by) - ar - br)
        return best

    def _prediction_errors(self, t_end):
        """ADE / FDE over the standard horizon, for every brain the same way."""
        H, st = config.PREDICTION_HORIZON, config.PREDICTION_STEP
        times = np.arange(st, H + 1e-9, st)
        ade, fde = [], []
        for t0, pr, true_id in self.preds:
            if t0 + H > t_end:
                continue
            track = self.actual.get(true_id)
            if not track:
                continue
            tt = np.array([a[0] for a in track])
            want = t0 + times
            idx = np.searchsorted(tt, want - 1e-6)
            if np.any(idx >= len(tt)) or np.any(np.abs(tt[np.minimum(idx, len(tt) - 1)] - want) > 0.06):
                continue                                    # person left the recorded area
            real = np.array([(track[i][1], track[i][2]) for i in idx])
            err = np.hypot(*(pr.at(times) - real).T)
            ade.append(err.mean())
            fde.append(err[-1])
        return (float(np.mean(ade)) if ade else math.nan, float(np.mean(fde)) if fde else math.nan)

    def finish(self, info, brain=""):
        sim = self.sim
        crossers = info["crossers"]
        graded = [c for c in crossers if c["expected"] in GRADED]
        correct = sum(1 for c in graded if is_correct(c))
        reacts = [self.reaction[i] for i in self.reaction]
        ade, fde = self._prediction_errors(sim.t)
        # a run that STOPPED at a contact (run_sim.py without --drive-through) ends inside the step
        # that made it, so step() never saw it: count that contact here
        if info["result"] == "collision_pedestrian":
            self.ped_collisions = max(self.ped_collisions, 1)
        if info["result"] == "collision_vehicle":
            self.vehicle_collisions = max(self.vehicle_collisions, 1)
        row = {
            "brain": brain, "seed": info["seed"], "result": info["result"],
            "success": int(info["result"] == "goal" and self.ped_collisions == 0 and self.vehicle_collisions == 0),
            "ped_collisions": self.ped_collisions, "vehicle_collisions": self.vehicle_collisions,
            "contacts_moving": self.contacts_moving,
            "min_gap": round(info["min_gap"], 3), "near_misses": self.near_misses,
            "min_ttc": round(self.min_ttc, 2) if math.isfinite(self.min_ttc) else 99.0,
            "time": round(info["time"], 1), "path_length": round(info["path_length"], 1),
            "time_stopped": round(self.time_stopped, 1),
            "hard_brakes": self.hard_brakes, "max_decel": round(self.max_decel, 2),
            "steer_jerk": round(self.jerk_sum / max(1, self.jerk_n), 3),
            "correct_actions": correct, "graded_people": len(graded),
            "reaction_gap": round(float(np.mean(reacts)), 2) if reacts else math.nan,
            "ade": round(ade, 3), "fde": round(fde, 3),
        }
        gs = getattr(self.driver, "gate_stats", None) if self.driver is not None else None
        if gs is not None and gs[1]:                   # MOTION_GATE: share of predictions set to "stays put"
            row["gate_share"] = round(gs[0] / gs[1], 3)
        pl = getattr(self.driver, "planner", None) if self.driver is not None else None
        ws = getattr(pl, "wobble_stats", None)
        if config.WOBBLE_RULE and ws is not None:      # WOBBLE_RULE: times it held the car, seconds held
            row["wobble_holds"], row["wobble_held_s"] = int(ws[0]), round(float(ws[1]), 1)
        per =getattr(self.driver, "perception", None) if self.driver is not None else None
        if hasattr(per, "stats_row"):                  # camera + YOLO: how well it saw (evaluation only)
            row.update(per.stats_row())
        people = []
        for c, log in zip(crossers, sim.crosser_log):
            c = dict(c, ped_id=log["ped_id"])
            people.append({"brain": brain, "seed": info["seed"], "name": c["name"], "expected": c["expected"],
                           "action": c["action"], "min_gap": round(c["min_gap"], 3), "behaviour": c["behaviour"],
                           "side": c["side"], "contact": round(float(c["contact"]), 2), "zebra": c["zebra"],
                           "cleared": bool(c.get("cleared", False)), "correct": is_correct(c),
                           "reaction_gap": round(self.reaction[c["ped_id"]], 2) if c["ped_id"] in self.reaction
                           else math.nan})
        return row, people


SUMMARY = [  # (column, label, how to combine over runs)
    ("success", "Success rate (%)", "pct"),
    ("ped_collisions", "Runs hitting a person (%)", "pct_any"),
    ("vehicle_collisions", "Runs hitting a car (%)", "pct_any"),
    ("min_gap", "Min gap to people (m)", "mean"),
    ("near_misses", "Near misses per run", "mean"),
    ("min_ttc", "Min time-to-collision (s)", "mean"),
    ("time", "Time to goal (s)", "mean"),
    ("path_length", "Path length (m)", "mean"),
    ("time_stopped", "Time stopped (s)", "mean"),
    ("hard_brakes", "Hard brakes per run", "mean"),
    ("max_decel", "Strongest braking (m/s2)", "mean"),
    ("steer_jerk", "Steering jerk (rad/s2)", "mean"),
    ("correct_pct", "Correct action (%)", "mean"),
    ("reaction_gap", "Reaction gap (m)", "mean"),
    ("ade", "ADE (m)", "mean"),
    ("fde", "FDE (m)", "mean"),
]


def summarise(rows):
    """Average the per-run numbers: {label: value}."""
    out = {}
    for col, label, how in SUMMARY:
        if col == "correct_pct":
            vals = [100.0 * r["correct_actions"] / r["graded_people"] for r in rows if r["graded_people"]]
        else:
            vals = [r[col] for r in rows if not (isinstance(r[col], float) and math.isnan(r[col]))]
        if not vals:
            out[label] = math.nan
        elif how == "pct":
            out[label] = 100.0 * sum(vals) / len(vals)
        elif how == "pct_any":
            out[label] = 100.0 * sum(1 for v in vals if v > 0) / len(vals)
        else:
            out[label] = float(np.mean(vals))
    return out
