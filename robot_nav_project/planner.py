"""planner.py - the shared planner, and the Driver that ties everything together.

    perception (what the car sees) -> brain (where people will be) -> planner -> car

Each control step (0.1 s) the planner:
  1. works out the traffic RULES: speed limit for bends, red lights, waiting
     before a left turn, stopping for people on a crossing (zebra = always stop,
     never swerve), slowing for the goal;
  2. tries CANDIDATE paths: a sideways target (stay on the route, shift a
     little left or right, move into the next lane, or into the oncoming lane)
     combined with a target speed (full, slower ... stop);
  3. rolls every candidate PLAN_HORIZON seconds into the future and checks it
     against where the brain says each person will be at those same times,
     against where every nearby car will be, and against the road (no driving
     onto parking spaces or sidewalks, no swerving inside junctions);
  4. scores the safe ones (closeness to people and cars, distance from the
     route, using the oncoming lane, going slower, changing the plan) and
     drives the cheapest one for one step - then does it all again.
The car only leaves its lane when a person is in the way; for slow cars ahead
it just follows them. If no candidate is safe it brakes as hard as it can.

    driver = Driver(sim, "predictive")      # or "reactive"
    state = sim.reset(seed=3); driver.reset()
    while not done:
        state, info = sim.step(*driver.act(state))
"""
import math

import numpy as np

import config
from brains import make_brain
from perception import Perception

OFF, SAME, ONCOMING, JUNCTION, PARKING = 0, 1, 2, 3, 4


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ======================================================================= the route as a frame
class RouteFrame:
    """The route resampled every `step` m (and extended straight past the goal),
    so a point can be described as (s = distance along the route, d = metres to
    its left) and back."""

    def __init__(self, waypoints, step=0.5, extend=30.0, start=None):
        pts = [tuple(map(float, start if start is not None else waypoints[0]))]
        for p in waypoints:
            if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-6:
                pts.append((float(p[0]), float(p[1])))
        pts = np.array(pts)
        seg = np.hypot(*(pts[1:] - pts[:-1]).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(cum[-1])
        end_dir = (pts[-1] - pts[-2]) / max(seg[-1], 1e-9)
        n = int(math.ceil((self.length + extend) / step)) + 1
        self.step = step
        self.s = np.arange(n) * step
        inside = np.minimum(self.s, self.length)
        x = np.interp(inside, cum, pts[:, 0]) + end_dir[0] * np.maximum(0.0, self.s - self.length)
        y = np.interp(inside, cum, pts[:, 1]) + end_dir[1] * np.maximum(0.0, self.s - self.length)
        self.xy = np.stack([x, y], axis=1)
        d = np.gradient(self.xy, axis=0)
        self.hdg = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        self._hint = 0.0

    def pose(self, s):
        """(xy (..., 2), heading (...)) on the route at distance(s) s."""
        s = np.asarray(s, dtype=float)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        h = np.interp(s, self.s, self.hdg)
        return np.stack([x, y], axis=-1), h

    def to_xy(self, s, d):
        xy, h = self.pose(s)
        d = np.asarray(d, dtype=float)
        return xy + np.stack([-np.sin(h) * d, np.cos(h) * d], axis=-1)

    def project(self, x, y, window=20.0):
        """(s, d) of a point, searching near the last answer (the car moves on)."""
        lo = max(0, int((self._hint - window) / self.step))
        hi = min(len(self.s) - 1, int((self._hint + window) / self.step) + 1)
        a, b = self.xy[lo:hi], self.xy[lo + 1:hi + 1]
        ab = b - a
        ap = np.array([x, y]) - a
        l2 = np.maximum((ab * ab).sum(1), 1e-12)
        t = np.clip((ap * ab).sum(1) / l2, 0.0, 1.0)
        dist = np.hypot(*(ap - ab * t[:, None]).T)
        k = int(np.argmin(dist))
        s = float(self.s[lo + k] + t[k] * self.step)
        cross = ab[k, 0] * ap[k, 1] - ab[k, 1] * ap[k, 0]
        d = float(math.copysign(dist[k], cross))
        self._hint = s
        return s, d


# ======================================================================= what is beside the route
def _project_many(points, poly_pts, chunk=4000):
    """Project many points onto one polyline: (s, lateral, distance, heading) each."""
    a, b = poly_pts[:-1], poly_pts[1:]
    ab = b - a
    seg = np.hypot(ab[:, 0], ab[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    hdg = np.arctan2(ab[:, 1], ab[:, 0])
    l2 = np.maximum(seg * seg, 1e-12)
    out_s, out_lat, out_d, out_h = [], [], [], []
    for i in range(0, len(points), chunk):
        p = points[i:i + chunk]
        ap = p[:, None, :] - a[None, :, :]
        t = np.clip((ap * ab[None]).sum(2) / l2[None], 0.0, 1.0)
        diff = ap - ab[None] * t[..., None]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        k = np.argmin(dist, axis=1)
        r = np.arange(len(p))
        cross = ab[k, 0] * ap[r, k, 1] - ab[k, 1] * ap[r, k, 0]
        out_s.append(cum[k] + t[r, k] * seg[k])
        out_lat.append(cross / np.maximum(seg[k], 1e-12))
        out_d.append(dist[r, k])
        out_h.append(hdg[k])
    return (np.concatenate(out_s), np.concatenate(out_lat), np.concatenate(out_d), np.concatenate(out_h))


_LANE_CACHE = {}


class LaneGrid:
    """For points beside the route (every 0.5 m along it, every 0.25 m across,
    up to 7 m each side): is it a lane going OUR way, an ONCOMING lane, a
    JUNCTION, PARKING or OFF the road? Worked out once per route."""

    D_MAX, D_STEP = 7.0, 0.25

    def __init__(self, roadmap, frame):
        key = (id(roadmap), round(frame.length, 2), tuple(np.round(frame.xy[::20].ravel(), 2)))
        if key in _LANE_CACHE:
            self.codes = _LANE_CACHE[key]
            return
        d = np.arange(-self.D_MAX, self.D_MAX + 1e-9, self.D_STEP)
        nrm = np.stack([-np.sin(frame.hdg), np.cos(frame.hdg)], axis=1)
        pts = (frame.xy[:, None, :] + nrm[:, None, :] * d[None, :, None]).reshape(-1, 2)
        route_h = np.repeat(frame.hdg, len(d))
        codes = np.full(len(pts), OFF, dtype=np.int8)
        best = np.full(len(pts), np.inf)
        for e in roadmap.edges:
            s, lat, dist, h = _project_many(pts, np.array(e.center.pts))
            ok = (dist <= e.half + 1e-6) & (s >= e.clip_a - 1e-6) & (s <= e.center.length - e.clip_b + 1e-6) \
                & (dist < best)
            if not ok.any():
                continue
            best[ok] = dist[ok]
            lane_h = np.where(lat < 0, h, h + np.pi)            # right of the centre line = forward lanes
            same = np.cos(lane_h - route_h) > 0
            c = np.where(np.abs(lat) > e.drive_half + 1e-6, PARKING, np.where(same, SAME, ONCOMING))
            codes[ok] = c[ok]
        for n in roadmap.nodes:
            if n.kind == "junction":
                inside = (np.abs(pts[:, 0] - n.x) <= n.hx) & (np.abs(pts[:, 1] - n.y) <= n.hy)
                codes[inside] = JUNCTION
        self.codes = codes.reshape(len(frame.s), len(d))
        _LANE_CACHE[key] = self.codes
        self.step = frame.step

    def lookup(self, s, d, step=0.5):
        i = np.clip(np.rint(np.asarray(s) / step).astype(int), 0, self.codes.shape[0] - 1)
        j = np.clip(np.rint((np.asarray(d) + self.D_MAX) / self.D_STEP).astype(int), 0, self.codes.shape[1] - 1)
        return self.codes[i, j]


# ======================================================================= other cars
def predict_vehicles(vehicles, times, robot, me_s=None):
    """Where each sensed car will be at `times`: it follows its lane (and the
    turns it has chosen - like reading its indicators) at its current speed
    and acceleration. Returns circle centres (n, K, 2) and radii (n,).
    A car right behind us in our own lane is left out (it has to brake for us)."""
    centres, radii = [], []
    ch, sh = math.cos(robot.heading), math.sin(robot.heading)
    for v in vehicles:
        dx, dy = v.x - robot.x, v.y - robot.y
        along, across = dx * ch + dy * sh, -dx * sh + dy * ch
        if along < -1.0 and abs(across) < 1.6 and math.cos(v.heading - robot.heading) > 0.7:
            continue
        els = [v.element] + list(v.queue)
        acc = min(1.0, max(-3.0, v.acc))
        pos = []
        for t in times:
            if acc < 0 and v.v + acc * t < 0:
                dist = v.v * v.v / (2 * -acc)
            else:
                dist = v.v * t + 0.5 * acc * t * t
            ss, k = v.s + max(0.0, dist), 0
            while k < len(els) - 1 and ss > els[k].length:
                ss -= els[k].length
                k += 1
            pos.append(els[k].poly.point_at(min(ss, els[k].length)))
        pos = np.array(pos)                                  # (K, 3): x, y, heading
        offs = list(v._offsets)
        if config.PACING_SHADOW > 0 and getattr(v, "pacing", False):
            # a car keeping level with us (the escort) moves on when we do: the lane beside us is taken
            # for PACING_SHADOW m ahead of it too, so we can't cut in front of it
            front, rr = max(v._offsets)
            offs += [(front + k, rr) for k in np.arange(1.0, config.PACING_SHADOW + 1e-9, 1.0)]
        for o, r in offs:
            centres.append(pos[:, :2] + np.stack([np.cos(pos[:, 2]) * o, np.sin(pos[:, 2]) * o], axis=1))
            radii.append(r)
    if not centres:
        return np.zeros((0, len(times), 2)), np.zeros(0)
    return np.array(centres), np.array(radii)


# ======================================================================= the planner
class Planner:
    def __init__(self, sim):
        self.sim = sim
        self.times = np.arange(0.0, config.PLAN_HORIZON + 1e-9, config.PLAN_DT)
        lo, hi, st = config.PLAN_OFFSETS
        self.offsets = np.round(np.arange(lo, hi + 1e-9, st), 3)
        # every sideways target can be reached two ways: a GENTLE move (longer, the normal choice)
        # or a QUICK one (the original, for when there is no room for the gentle one)
        self.stretch = np.ones(len(self.offsets))
        if config.PLAN_GENTLE > 1.0:
            self.stretch = np.concatenate([np.full(len(self.offsets), config.PLAN_GENTLE), self.stretch])
            self.offsets = np.concatenate([self.offsets, self.offsets])
        self.fractions = np.array(config.PLAN_SPEEDS, dtype=float)
        r = sim.robot
        self.car_offsets = np.array([o for o, _ in r._circles])
        self.car_radius = max(rad for _, rad in r._circles)
        self.half_width = config.CAR_WIDTH / 2

    def reset(self, waypoints, start=None):
        self.frame = RouteFrame(waypoints, start=start)
        self.wait = 0.0
        self._lt = None
        self.lanes = LaneGrid(self.sim.world.roadmap, self.frame)
        self.d_target = 0.0
        self.yaw_rate = 0.0                 # rad/s, the steering state (changes smoothly)
        self._pending = (0, 0)              # a new sideways move waiting to be confirmed: (direction, steps)
        self._acc = 0.0                     # m/s^2, the current acceleration (changes smoothly)
        self.status = "driving"
        self.reacting_to = None
        self.chosen_xy = None
        self.s, self.d = self.frame.project(self.sim.robot.x, self.sim.robot.y)
        self._crossings = self._crossings_on_route()
        self._first = True                  # the very first step may point the car the right way
        self._wob = None                    # WOBBLE_RULE: dict(id, since, released) for the person being watched
        self.wobble_stats = [0, 0.0, 0]     # WOBBLE_RULE: times it held the car, seconds held, creeps after max wait

    def _crossings_on_route(self):
        """Painted crossings the route goes over: (s along the route, crossing)."""
        out = []
        for c in self.sim.world.roadmap.crossings:
            if c.kind not in ("zebra", "signal"):
                continue
            xy = self.frame.xy[:int(self.frame.length / self.frame.step) + 1]
            dist = np.hypot(xy[:, 0] - c.center[0], xy[:, 1] - c.center[1])
            k = int(np.argmin(dist))
            if dist[k] < c.half:
                out.append((float(self.frame.s[k]), c))
        return out

    # ---------- 1. traffic rules: the fastest the car may go, and why ----------
    def rules(self, tracks):
        sim, r = self.sim, self.sim.robot
        vmax = config.ROBOT_MAX_SPEED
        limits = [(vmax, "driving")]
        stops = []                     # route positions (s of the car's centre) the car must not pass
        remaining = self.frame.length - self.s
        limits.append((max(0.0, remaining), "arriving at the goal"))
        # bends: compare the direction now with the route 8 m ahead
        h_now = float(self.frame.pose(self.s)[1])
        h_far = float(self.frame.pose(self.s + 8.0)[1])
        limits.append((vmax * max(config.BEND_MIN_SPEED, math.cos(h_far - h_now)), "slowing for the bend"))
        stop = sim.light_ahead()
        if stop is not None:
            limits.append(((stop - 0.5) * 0.8, "red light"))
            stops.append(self.s + stop)
        if self._lt is not None or float(_wrap(float(self.frame.pose(self.s + 18.0)[1]) - h_now)) > 0.5:
            wait_s = self._left_turn_wait()
            if wait_s is not None:
                gap = wait_s - self.s
                limits.append((max(0.0, gap - 0.3) * 0.8, "waiting for oncoming traffic to turn left"))
                stops.append(wait_s)
        # crossings: someone on (or stepping onto) a crossing ahead -> stop before it, no swerving
        lock = False
        front = config.CAR_LENGTH / 2
        for s_c, c in self._crossings:
            near_edge = s_c - c.width / 2
            ahead = near_edge - self.s - front
            if not -c.width - front < ahead < 25.0:
                continue
            for tr in tracks.values():
                x, y = tr.position
                dx, dy = x - c.center[0], y - c.center[1]
                along = abs(dx * c.along[0] + dy * c.along[1])
                across = abs(dx * c.across[0] + dy * c.across[1])
                on_it = along <= c.width / 2 + 0.5 and across <= c.half + 0.1
                stepping_on = c.kind == "zebra" and along <= c.width / 2 + 0.5 and across <= c.half + config.YIELD_ZONE
                if (on_it or stepping_on) and self._clear_of_us(tr, s_c):
                    continue                                 # already past our lane and walking away
                if on_it or stepping_on:
                    lock = True
                    if ahead > -0.5:                         # not past the line yet
                        limits.append((max(0.0, ahead - 1.0) * 0.8,
                                       "stopping: person on the zebra crossing" if c.kind == "zebra"
                                       else "stopping: person on the crossing"))
                        stops.append(self.s + max(0.0, ahead - 0.5))
                    break
        if config.WOBBLE_RULE:
            wl = self._wobble_limit(tracks)
            if wl is not None:
                limits.append(wl)
        v_cap, why = min(limits, key=lambda a: a[0])
        self.stop_s = min(stops) if stops else None
        self.stop_why = min(((a, b) for a, b in limits if b not in ("driving", "slowing for the bend",
                                                                     "arriving at the goal")),
                            default=(0.0, "stopping at the line"))[1] if stops else None
        return max(0.0, min(vmax, v_cap)), why, lock

    # ---------- (WOBBLE_RULE, idea: Anirudh) the person in front hesitates: wait until they move steadily ----------
    @staticmethod
    def _wobble_motion(track, t):
        """(wobbled, steady) for one track, or None if its history is too short.
        Velocities every 0.25 s, each from 0.5 s of movement. wobbled: in the last WOBBLE_WINDOW s the
        person both walked (> WOBBLE_FAST) and stood (< WOBBLE_SLOW_PED), or turned back (two velocities
        > 0.4 m/s pointing apart). steady: over the last WOBBLE_STEADY s they walked the same way the whole
        time (all > 0.4 m/s, directions within ~45 deg) or stood still the whole time."""
        h = getattr(track, "history", None)
        if not h or len(h) < 6:
            return None
        h = np.asarray(h, dtype=float)
        t_end = h[-1, 0]
        span = min(config.WOBBLE_WINDOW + 0.5, t_end - h[0, 0])
        if span < config.WOBBLE_STEADY + 0.5:
            return None
        ts = t_end - np.arange(0.0, span + 1e-9, 0.25)[::-1]
        px, py = np.interp(ts, h[:, 0], h[:, 1]), np.interp(ts, h[:, 0], h[:, 2])
        vel = np.stack([px[2:] - px[:-2], py[2:] - py[:-2]], axis=1) / 0.5
        tv = ts[2:]
        sp = np.hypot(vel[:, 0], vel[:, 1])

        def turned(v, s, lim):
            fast = s > 0.4
            if fast.sum() < 2:
                return False
            a, n = v[fast], s[fast]
            dots = a @ a.T
            return bool((dots < lim * n[:, None] * n[None, :]).any())

        win = tv >= t_end - config.WOBBLE_WINDOW - 1e-6
        wobbled = (sp[win].max() > config.WOBBLE_FAST and sp[win].min() < config.WOBBLE_SLOW_PED) or \
            turned(vel[win], sp[win], -0.3)
        last = tv >= t_end - config.WOBBLE_STEADY - 1e-6
        walking = bool((sp[last] > 0.4).all()) and not turned(vel[last], sp[last], 0.7)
        standing = bool((sp[last] < config.WOBBLE_SLOW_PED).all())
        return wobbled, walking or standing

    def _wobble_limit(self, tracks):
        """A speed limit while the person the car gives way to is unsteady, or None.
        Watches only the person the planner reacted to last step (the one in front of the car) -
        and keeps watching them until they have moved steadily for WOBBLE_STEADY s and the gentle
        start is over, even if the planner stops reacting to them meanwhile (a stopped car often
        is no longer "in conflict" with anyone)."""
        t, r = self.sim.t, self.sim.robot
        v0 = math.hypot(r.vx, r.vy)
        w = self._wob
        ids = [w["id"]] if w else []
        if self.reacting_to is not None and self.reacting_to not in ids:
            ids.append(self.reacting_to)
        hint = self.frame._hint
        for pid in ids:
            tr = tracks.get(pid)
            front = False
            if tr is not None:
                s_p, d_p = self.frame.project(*tr.position)
                front = 0.0 < s_p - self.s < 15.0 and abs(d_p - self.d) < 4.0
            if not front:
                if w and w["id"] == pid:
                    self._wob = w = None                       # gone, behind the car or far away: stop watching
                continue
            m = self._wobble_motion(tr, t)
            if m is None:
                continue
            wobbled, steady = m
            if w is None:
                if wobbled and not steady:
                    self._wob = w = dict(id=pid, first=t, released=None)
                    self.wobble_stats[0] += 1
                continue
            if w["id"] != pid:
                continue
            if w["released"] is None:
                if steady or not wobbled:
                    w["released"] = t
            elif wobbled and not steady:                      # unsteady again (seed 11: walked off, then stopped)
                w["released"] = None
                self.wobble_stats[0] += 1
            elif t - w["released"] > config.WOBBLE_START_TIME:
                # (WOBBLE_UNTIL_PASSED) ... and not while the car is still close behind / beside them
                near = s_p - self.s < config.WOBBLE_PASS_DIST and abs(d_p - self.d) < 3.0
                if not (config.WOBBLE_UNTIL_PASSED and near and t - w["released"] < config.WOBBLE_PASS_MAX):
                    self._wob = w = None
        self.frame._hint = hint
        if w is None:
            return None
        if w["released"] is not None:
            return config.WOBBLE_START, "gentle start: the person ahead was unsteady"
        self.wobble_stats[1] += config.CONTROL_DT
        if t - w["first"] > config.WOBBLE_MAX_WAIT:
            self.wobble_stats[2] += 1
            return config.WOBBLE_CREEP, "creeping: the person ahead keeps hesitating"
        cap = 0.0 if v0 < config.WOBBLE_START + 0.1 else config.WOBBLE_SLOW
        return cap, "waiting: the person ahead is unsteady"

    def _clear_of_us(self, track, s_c):
        """True if a person on a crossing is already past the car's lane plus one
        more lane and walking away from it - no need to keep waiting."""
        from brains import estimate_velocity
        x, y = track.position
        xy, h = self.frame.pose(s_c)
        nx, ny = -math.sin(float(h)), math.cos(float(h))
        lat = (x - float(xy[0])) * nx + (y - float(xy[1])) * ny - self.d      # metres left of the car's path
        vx, vy = estimate_velocity(track)
        v_lat = vx * nx + vy * ny
        if abs(lat) <= config.CAR_WIDTH / 2 + config.LANE_WIDTH + 0.5:
            return False
        if lat * v_lat > 0.05:
            return True
        # (ZEBRA_STILL_CLEAR) someone standing still beyond the next lane is not coming into our path either
        return config.ZEBRA_STILL_CLEAR and math.hypot(vx, vy) < config.STILL_GUARD_SPEED

    def _left_turn_wait(self):
        """Turning left: route position (s of the car's centre) where the car must
        wait, or None. It waits at the stop line - or, if it already rolled over
        the line, still straight in its own lane a couple of metres further - until
        it has the green arrow or no oncoming car is within LEFT_TURN_GAP metres
        (the car turns slowly, so it needs a big gap)."""
        sim = self.sim
        front = config.CAR_LENGTH / 2
        if self._lt is None:
            lane, s_l = sim.robot_lane()
            if lane is None or "left" not in getattr(lane, "turns", ()):
                return None
            to_end = lane.length - s_l
            if not front - 0.5 < to_end < 25.0 + front:
                return None
            self._lt = (lane, self.s + to_end - front)            # centre position at the stop line
        lane, s_line = self._lt
        hold = s_line + config.LEFT_TURN_HOLD
        if self.s > hold + 0.3:
            self._lt = None                                         # committed: finish the turn
            return None
        if lane.signal is not None:
            sig, arm = lane.signal
            if sig.axis == "x<" and sig.vehicle_color(arm) == "green":
                return None                                         # protected green arrow
        node, arm = lane.end_node, lane.arm_at_end
        opposite = [l for l in sim.world.roadmap.lanes if l.end_node is node and
                    l.arm_at_end == (-arm[0], -arm[1])]
        wait_at = s_line if self.s <= s_line + 0.2 else hold
        for v in self._vehicles:
            for op in opposite:
                if v.element is op:
                    to_junction = op.length - v.s
                    red = op.signal is not None and op.signal[0].vehicle_color(op.signal[1]) == "red"
                    if red and to_junction > 1.0:
                        continue                                    # they have red and will stop
                    if to_junction < 12.0 or (v.v > 0.5 and to_junction < config.LEFT_TURN_GAP):
                        return wait_at
                elif getattr(v.element, "lane_in", None) is op and v.element.turn != "left":
                    return wait_at                                  # already coming through the junction
        return None

    # ---------- 2-4. candidates, checks, costs ----------
    def plan(self, predictions, vehicles):
        sim, r = self.sim, self.sim.robot
        self.s, self.d = self.frame.project(r.x, r.y)
        s0, d0 = self.s, self.d
        v0 = math.hypot(r.vx, r.vy)
        self._vehicles = vehicles
        v_cap, why, lock = self.rules(self._tracks)
        T, A = self.times, config.ROBOT_MAX_ACCEL

        # speeds: target speeds; slowing down gently (COMFORT_DECEL) or hard (the car's maximum)
        targets = np.unique(np.clip(self.fractions * v_cap, 0.0, None))[::-1]
        v_targets = np.concatenate([targets, targets[targets < v0 - 0.05]])
        hard = np.zeros(len(v_targets), dtype=bool)
        hard[len(targets):] = True
        decel = np.where(hard, A, config.COMFORT_DECEL)[:, None]
        up = np.minimum(v_targets[:, None], v0 + A * T[None, :])
        down = np.maximum(v_targets[:, None], v0 - decel * T[None, :])
        v = np.where(v_targets[:, None] >= v0, up, down)                         # (S, K)
        s = s0 + np.concatenate([np.zeros((len(v_targets), 1)),
                                 np.cumsum((v[:, 1:] + v[:, :-1]) / 2 * np.diff(T)[None], axis=1)], axis=1)
        speed_cost = (v_cap - v_targets) / config.ROBOT_MAX_SPEED
        if self.stop_s is not None and self.stop_s > s0 + 0.2:
            # one more option: keep going, then brake gently to stop right at the line
            vl, sl = [v0], [s0]
            for dt in np.diff(T):
                room = max(0.0, self.stop_s - sl[-1])
                want = min(v_cap, math.sqrt(2 * config.COMFORT_DECEL * room))
                nv = min(want, vl[-1] + A * dt) if want >= vl[-1] else max(want, vl[-1] - A * dt)
                sl.append(sl[-1] + (nv + vl[-1]) / 2 * dt)
                vl.append(nv)
            v = np.vstack([v, vl])
            s = np.vstack([s, sl])
            v_targets = np.append(v_targets, vl[1])
            hard = np.append(hard, False)
            speed_cost = np.append(speed_cost, np.mean(v_cap - np.array(vl)) / config.ROBOT_MAX_SPEED)

        # sideways: smooth move from d0 to each target over a distance that grows with the shift
        d_t = self.offsets[:, None, None]                                       # (D, 1, 1)
        shift = d_t - d0
        # (PLAN_TIGHT_SHIFT) standing still and held up: a car creeping off can steer round in a shorter
        # distance than one at speed - without this, a car that had stopped close behind a person standing
        # in its lane could never get round them (the shortest sideways move was 3 m of road)
        self._tight = bool(config.PLAN_TIGHT_SHIFT) and v0 < config.PLAN_TIGHT_SPEED and \
            self.wait >= config.PLAN_TIGHT_WAIT
        sl = config.PLAN_TIGHT_SHIFT if self._tight else config.PLAN_SHIFT_LENGTH
        L = np.maximum(sl[0], sl[1] * np.abs(shift)) * self.stretch[:, None, None]
        u = np.clip((s[None] - s0) / L, 0.0, 1.0)                               # (D, S, K)
        smooth = u * u * (3 - 2 * u)
        d = d0 + shift * smooth
        slope = shift * 6 * u * (1 - u) / L
        xy_route, h_route = self.frame.pose(s)                                  # (S, K, 2), (S, K)
        nx, ny = -np.sin(h_route), np.cos(h_route)
        px = xy_route[None, ..., 0] + nx[None] * d
        py = xy_route[None, ..., 1] + ny[None] * d
        heading = h_route[None] + np.arctan(slope)
        cx = px[..., None] + np.cos(heading)[..., None] * self.car_offsets            # (D, S, K, 3)
        cy = py[..., None] + np.sin(heading)[..., None] * self.car_offsets

        # the road: no parking lane / sidewalk, no swerving inside junctions, note the oncoming lane
        dd = np.stack([d - self.half_width, d, d + self.half_width], axis=-1)    # (D, S, K, 3)
        codes = self.lanes.lookup(np.broadcast_to(s[None, ..., None], dd.shape), dd)
        bad_road = np.isin(codes, (OFF, PARKING)).any(axis=(2, 3))
        junction_shift = ((codes == JUNCTION).any(axis=3) &
                          (np.abs(d) > max(0.4, abs(d0) + 0.05))).any(axis=2)
        oncoming = (codes == ONCOMING).any(axis=3).mean(axis=2)
        on_route = np.abs(self.offsets) < 0.3
        bad_road[on_route] = False                      # the route itself is always drivable
        junction_shift[on_route] = False
        oncoming[on_route] = 0.0                        # (cutting a tight corner is not "using the oncoming lane")

        # people: closest approach to where the brain says they will be, at the same times.
        # Only the moments when the car is still moving count (a stopped car can't hit anyone),
        # and closeness costs more in the near future than in 3-4 s (the plan is redone every step).
        moving = (v > 0.05)[None, :, :]                                          # (1, S, K)
        moving[..., 0] = True
        weight = np.exp(-T / 4.0)[None, None, :]
        c_ped = np.full(cx.shape[:2], np.inf)
        close_ped = np.zeros(cx.shape[:2])
        who = np.full(cx.shape[:2], -1)
        reach = v0 * T[-1] + 0.5 * A * T[-1] ** 2 + 8.0             # farther than this can't matter
        predictions = [pr for pr in predictions
                       if math.hypot(pr.xy[0][0] - r.x, pr.xy[0][1] - r.y) < reach + 5.0 * T[-1]]
        if predictions:
            P = np.stack([pr.at(T) for pr in predictions])                       # (N, K, 2)
            pr_r = np.array([pr.radius for pr in predictions])
            gx = cx[..., None] - P[:, :, 0].T[None, None, :, None, :]           # (D, S, K, 3, N)
            gy = cy[..., None] - P[:, :, 1].T[None, None, :, None, :]
            gap = (np.hypot(gx, gy) - self.car_radius - pr_r).min(axis=3)        # (D, S, K, N)
            gap = np.where(moving[..., None], gap, np.inf)
            ped_gap = gap                                                        # kept for the "clear for now" check
            now_ped = gap[0, 0, 0, :].copy()                                     # (N,) gaps right now
            per = gap.min(axis=2)                                                # (D, S, N)
            c_ped = per.min(axis=2)
            who = np.array([pr.id for pr in predictions])[per.argmin(axis=2)]
            close_ped = (np.clip(config.PED_COMFORT - gap.min(axis=3), 0.0, None) * weight).max(axis=2)
        # other cars
        c_veh = np.full(cx.shape[:2], np.inf)
        close_veh = np.zeros(cx.shape[:2])
        V, vr = predict_vehicles(vehicles, T, r)
        if len(vr):
            gx = cx[..., None] - V[:, :, 0].T[None, None, :, None, :]
            gy = cy[..., None] - V[:, :, 1].T[None, None, :, None, :]
            gap = (np.hypot(gx, gy) - self.car_radius - vr).min(axis=(3, 4))    # (D, S, K)
            gap = np.where(moving, gap, np.inf)
            c_veh = gap.min(axis=2)
            close_veh = (np.clip(config.VEH_COMFORT - gap, 0.0, None) * weight).max(axis=2)
        # (STANDING_CROSS_BLOCK) a car standing ACROSS the way ahead (an oncoming car stopped in the junction,
        # say): if driving on at full speed would run into it, creeping slowly towards it only boxes both
        # in (it is often waiting for us) - so on that sideways row the car waits where it is
        still_cross = np.zeros(len(self.offsets), dtype=bool)
        if config.STANDING_CROSS_BLOCK and vehicles:
            across = []
            hint = self.frame._hint                     # project() remembers its last answer: keep the car's
            for vh in vehicles:
                if vh.v > 0.3 or math.hypot(vh.x - r.x, vh.y - r.y) > 25.0:
                    continue
                s_v, _ = self.frame.project(vh.x, vh.y)
                _, h_v = self.frame.pose(np.array([s_v]))
                if math.cos(vh.heading - float(np.ravel(h_v)[0])) < 0.85:
                    across.append(vh)
            self.frame._hint = hint
            if across:
                Vs, vrs = predict_vehicles(across, T, r)
                if len(vrs):
                    gxs = cx[:, 0, :, :, None] - Vs[:, :, 0].T[None, :, None, :]       # (D, K, 3, n) at full speed
                    gys = cy[:, 0, :, :, None] - Vs[:, :, 1].T[None, :, None, :]
                    g_full = (np.hypot(gxs, gys) - self.car_radius - vrs).min(axis=(1, 2, 3))
                    still_cross = g_full < config.VEH_MARGIN

        # further ahead: is the lane at each sideways position blocked by someone standing (or
        # predicted to be) in it? The same for every speed - it only helps choose WHICH lane:
        # slowing down behind a person standing in the lane only delays the problem.
        blocked_end = np.zeros(cx.shape[:2], dtype=bool)
        # ... and (STILL_CARS_BLOCK) the same for a car keeping level with us (the escort): the lane it
        # fills is no way round a person - without this the car crept "towards" it at P4
        still = []
        if config.STILL_CARS_BLOCK:
            for vh in vehicles:
                pacing = config.PACING_SHADOW > 0 and getattr(vh, "pacing", False)
                if pacing:
                    offs = list(vh._offsets)
                    if pacing:
                        front, rr = max(vh._offsets)
                        offs += [(front + k, rr) for k in np.arange(1.0, config.PACING_SHADOW + 1e-9, 1.0)]
                    still += [(vh.x + math.cos(vh.heading) * o, vh.y + math.sin(vh.heading) * o, rr) for o, rr in offs]
        if predictions or still:
            ahead = s0 + config.CAR_LENGTH / 2 + np.arange(1.0, config.PLAN_CORRIDOR + 1e-9, 1.0)   # (M,)
            ex = self.frame.to_xy(np.broadcast_to(ahead[None], (len(self.offsets), len(ahead))),
                                  np.broadcast_to(self.offsets[:, None], (len(self.offsets), len(ahead))))
            lane_blocked = np.zeros(len(self.offsets), dtype=bool)
            if predictions:
                F = np.stack([pr.at(T[-1:])[0] for pr in predictions])           # (N, 2)
                g = np.hypot(ex[..., None, 0] - F[:, 0], ex[..., None, 1] - F[:, 1]) - self.car_radius - pr_r
                lane_blocked |= g.min(axis=(1, 2)) < config.PED_MARGIN            # (D,)
            if still:
                sc = np.array(still)
                g = np.hypot(ex[..., None, 0] - sc[:, 0], ex[..., None, 1] - sc[:, 1]) - self.car_radius - sc[:, 2]
                car_blocked = g.min(axis=(1, 2)) < config.VEH_MARGIN
                car_blocked[on_route] = False                # our own lane: a car ahead is just followed
                lane_blocked |= car_blocked
            blocked_end = np.broadcast_to(lane_blocked[:, None], cx.shape[:2])

        # people safe: every person keeps PED_MARGIN - except someone the car is ALREADY closer to
        # (it squeezed past them): for them, paths that don't make the gap any smaller are fine,
        # otherwise the car would freeze right next to them
        if predictions:
            margins = np.minimum(config.PED_MARGIN, np.maximum(0.05, now_ped - 0.01))
            ped_ok = (per >= margins[None, None, :]).all(axis=2)
            ped_room = (per - margins[None, None, :]).min(axis=2)
            soon = T <= config.PLAN_CONFIRM_CLEAR                                # clear of everyone for now?
            ped_ok_soon = (ped_gap[:, :, soon, :].min(axis=2) >= margins[None, None, :]).all(axis=2)
        else:
            ped_ok = np.ones(cx.shape[:2], dtype=bool)
            ped_room = np.full(cx.shape[:2], np.inf)
            ped_ok_soon = ped_ok
        road_ok = ~bad_road & ~junction_shift & (c_veh >= config.VEH_MARGIN)
        if still_cross.any():
            road_ok &= ~(still_cross[:, None] & (v_targets[None, :] > 0.05))
        # (STOP_STANDOFF) someone predicted to stand still IN the lane ahead: on the sideways rows that would
        # pass too close to them, stop at least STOP_STANDOFF m (front of the car to the person) behind them,
        # so that steering round them later has room (the shortest sideways move needs PLAN_SHIFT_LENGTH[0]).
        # Not if the car is already closer than that, and not if no speed profile can stop in time.
        self._standoff = False
        if config.STOP_STANDOFF > 0 and predictions:
            hint = self.frame._hint
            for n, pr in enumerate(predictions):
                if np.ptp(P[n], axis=0).max() >= config.STOP_STANDOFF_STILL:
                    continue
                s_p, d_p = self.frame.project(float(P[n][0][0]), float(P[n][0][1]))
                s_lim = s_p - (config.CAR_LENGTH / 2 + pr_r[n] + config.STOP_STANDOFF)
                if not (s0 < s_lim and s_p - s0 < 25.0):
                    continue
                rows = np.abs(self.offsets - d_p) < config.CAR_WIDTH / 2 + pr_r[n] + config.PED_MARGIN
                stand_ok = s.max(axis=1) <= s_lim                                # (S,)
                if rows.any() and stand_ok.any():
                    road_ok &= ~(rows[:, None] & ~stand_ok[None, :])
                    self._standoff = True
            self.frame._hint = hint
        # stop lines (red light, waiting to turn left, crossing): don't roll past them -
        # unless the car can't stop in time any more (then it goes through, like at a yellow light)
        if self.stop_s is not None:
            stops_ok = s.max(axis=1) <= self.stop_s + 0.2                        # (S,)
            if stops_ok.any():
                road_ok &= stops_ok[None, :]
        safe = road_ok & ped_ok
        safe_soon = road_ok & ped_ok_soon

        vmax = config.ROBOT_MAX_SPEED
        cost = (config.COST_SIDEWAYS * np.abs(self.offsets)[:, None]
                + config.COST_ONCOMING * (oncoming > 0) + 2.0 * oncoming
                + (config.COST_SLOW + config.COST_WAIT * self.wait) * speed_cost[None, :]
                + config.COST_HARD_BRAKE * hard[None, :]
                + config.COST_CHANGE * np.abs(self.offsets - self.d_target)[:, None]
                + config.COST_QUICK_MOVE * ((self.stretch < config.PLAN_GENTLE) * np.abs(self.offsets - d0))[:, None]
                + (config.COST_SLOW + config.COST_WAIT * self.wait) * blocked_end
                + config.COST_PED_CLOSE * close_ped
                + config.COST_VEH_CLOSE * close_veh)

        # only leave the lane for a PERSON in the way (cars ahead: just follow them)
        keep = on_route | (np.abs(self.offsets - self.d_target) < 0.3)
        full = 0                                                    # index of v_cap in v_targets
        conflict = bool(np.any(keep & ((c_ped[:, full] < config.PED_COMFORT) | blocked_end[:, full])))
        allowed = np.ones_like(safe) if (conflict and not lock) else keep[:, None] & np.ones_like(safe)
        # which sideways targets END in the oncoming lane (a slow creep towards it stays out of it
        # inside the 4 s plan, so the share of the plan in that lane alone would miss it)
        s_end = s0 + L[:, 0, 0]
        d_end = self.offsets[:, None] + np.array([-self.half_width, 0.0, self.half_width])[None, :]
        onc_target = (self.lanes.lookup(np.repeat(s_end[:, None], 3, axis=1), d_end) == ONCOMING).any(axis=1)
        onc_target[on_route] = False
        if config.ONCOMING_WAIT > 0 and self.wait < config.ONCOMING_WAIT:
            # the oncoming lane is a last resort: first stop and wait for the person to move on;
            # only after ONCOMING_WAIT seconds held up may the car go round through it
            allowed = allowed & (oncoming <= 0) & ~onc_target[:, None]
        options = safe & allowed
        self.debug = dict(c_ped=c_ped, c_veh=c_veh, safe=safe, keep=keep, conflict=conflict, cost=cost,
                          v_targets=v_targets, bad_road=bad_road, junction_shift=junction_shift)
        if options.any():
            # steady decisions: once the car has really moved to one side, it does not flip to the other
            if config.PLAN_SIDE_LOCK and abs(d0) > 0.4 and abs(self.d_target) > 0.3:
                side = 1.0 if self.d_target > 0 else -1.0
                same = options & (self.offsets * side > -0.3)[:, None]
                if same.any():
                    options = same
            k = np.unravel_index(np.argmin(np.where(options, cost, np.inf)), cost.shape)
            emergency = False
            # ... and a NEW sideways move (leaving the lane, or changing side) must stay the best choice
            # for PLAN_CONFIRM seconds before the car starts it - as long as carrying on as it is stays
            # clear of everyone for the next PLAN_CONFIRM_CLEAR seconds (otherwise it acts at once)
            new, old_t = float(self.offsets[k[0]]), self.d_target
            leaving = abs(old_t) < 0.3 <= abs(new)
            flipping = abs(old_t) >= 0.3 and abs(new) >= 0.3 and old_t * new < 0
            if config.PLAN_CONFIRM > 0 and (leaving or flipping):
                sgn = 1 if new > old_t else -1
                self._pending = (sgn, self._pending[1] + 1 if self._pending[0] == sgn else 1)
                need = config.PLAN_CONFIRM
                if oncoming[k[0], k[1]] > 0 or onc_target[k[0]]:   # into the oncoming lane: be surer (the person in
                    need = max(need, config.ONCOMING_CONFIRM)   # the way is often just starting to walk off)
                if self._pending[1] * config.CONTROL_DT < need:
                    row = np.abs(self.offsets - old_t) < 0.3
                    hold = allowed & safe_soon & row[:, None] & ~hard[None, :]
                    if hold.any():
                        same_speed = hold[:, k[1]]
                        if config.HOLD_STANDING and v0 < 0.3:    # standing: wait standing (no creep-and-stop)
                            k = np.unravel_index(np.argmin(np.where(hold, v_targets[None, :], np.inf)), cost.shape)
                        elif same_speed.any():                   # keep the lane target, same speed as the new plan
                            k = (int(np.argmax(same_speed)), int(k[1]))
                        else:
                            k = np.unravel_index(np.argmin(np.where(hold, cost, np.inf)), cost.shape)
            else:
                self._pending = (0, 0)
        else:
            # nothing keeps the full margins: take the legal path with the most room,
            # and only brake hard (in a straight line) if even that is too close
            legal = ~bad_road & ~junction_shift & allowed
            room = np.where(legal, np.minimum(ped_room, c_veh - config.VEH_MARGIN), -np.inf)
            k = np.unravel_index(np.argmax(room), room.shape)
            emergency = not np.isfinite(room[k]) or min(c_ped[k], c_veh[k]) < 0.15
            if emergency:                                   # the hardest stop there is
                k = (int(np.argmin(np.abs(self.offsets - self.d_target))), int(np.argmin(v_targets - 10 * hard)))
        di, si = int(k[0]), int(k[1])
        d_new, v_new = float(self.offsets[di]), float(v_targets[si])
        self._stretch = float(self.stretch[di])
        if emergency:
            d_new = d0                                  # brake in a straight line, don't steer into anyone

        # who is the car reacting to (for the status text and the metrics)
        lane_keep = int(np.argmin(np.abs(self.offsets - self.d_target)))
        self.reacting_to = int(who[lane_keep, full]) if conflict and who[lane_keep, full] >= 0 else None
        if emergency:
            status = "emergency brake"
        elif not options.any():
            status = "squeezing past (not much room)"
        elif v_new < 0.05 and v0 < 0.5 and conflict:
            status = "stopped for a person"
        elif abs(d_new) > 0.3 and conflict:
            side = "left" if d_new > 0 else "right"
            lane = " into the oncoming lane" if oncoming[di, si] > 0 else ""
            status = f"swerving {side}{lane} around a person"
        elif abs(d_new - d0) > 0.3 and abs(d_new) < 0.3:
            status = "back into the lane"
        elif v_new < v_cap - 0.05 and conflict:
            status = "stopping for a person" if v_new == 0 else "slowing for a person"
        elif v_new < v_cap - 0.05 and self.stop_s is not None and self.stop_s - s0 < 8.0:
            status = self.stop_why
        elif v_new < v_cap - 0.05:
            status = "car ahead"
        else:
            status = why if v_cap < vmax - 0.1 else "driving"
        if v_new < v_cap - 0.05 and v0 < 0.5 and not lock:
            self.wait += config.CONTROL_DT                    # held up (not by a rule): impatience grows
        elif v0 > 1.0:
            self.wait = 0.0
        self.status = status
        self.d_target = d_new
        self.v_target = v_new
        self.chosen_xy = np.stack([px[di, si], py[di, si]], axis=1) if not emergency else \
            self.frame.to_xy(s0 + np.zeros(2), np.full(2, d0))
        self.options = (px, py, options)

        # steer at a point a little ahead on the chosen path
        look = max(config.PLAN_LOOKAHEAD[0], config.PLAN_LOOKAHEAD[1] * v0)
        sl = config.PLAN_TIGHT_SHIFT if self._tight else config.PLAN_SHIFT_LENGTH
        u_l = min(1.0, look / (max(sl[0], sl[1] * abs(d_new - d0)) * self._stretch))
        d_l = d0 + (d_new - d0) * u_l * u_l * (3 - 2 * u_l)
        tx, ty = self.frame.to_xy(s0 + look, d_l)
        hx, hy = tx - r.x, ty - r.y
        n = math.hypot(hx, hy)
        hx, hy = (hx / n, hy / n) if n > 1e-6 else (math.cos(r.heading), math.sin(r.heading))
        v_cmd = float(np.interp(config.CONTROL_DT, T, v[si]))   # the planned speed one step from now
        # gentle pull-away: when speeding up, the acceleration builds up smoothly (SPEED_JERK).
        # Braking always follows the plan exactly (smoothing it made the car pass people closer).
        if config.SPEED_JERK > 0 and not self._first:      # (the standing start keeps its own rule below)
            acc = (v_cmd - v0) / config.CONTROL_DT
            if acc <= 0:
                self._acc = 0.0
            else:
                self._acc = min(acc, self._acc + config.SPEED_JERK * config.CONTROL_DT)
                v_cmd = v0 + self._acc * config.CONTROL_DT
        # steer towards that point like a real steering wheel: the turn rate follows the heading
        # error smoothly (STEER_TIME), changes at most STEER_YAW_ACCEL per second (no instant
        # left-right flicks) and is never tighter than STEER_MIN_RADIUS (no spinning on the spot)
        dt = config.CONTROL_DT
        err = _wrap(math.atan2(hy, hx) - r.heading) if n > 1e-6 else 0.0
        if self._first:                     # standing at the start: just point the car the right way
            self._first = v_cmd < 0.05
            return hx * v_cmd, hy * v_cmd
        v_now = max(v0, v_cmd)
        want = err / config.STEER_TIME
        step = config.STEER_YAW_ACCEL * dt
        self.yaw_rate += min(step, max(-step, want - self.yaw_rate))
        lim = v_now / config.STEER_MIN_RADIUS
        self.yaw_rate = min(lim, max(-lim, self.yaw_rate))
        h = r.heading + self.yaw_rate * dt
        return math.cos(h) * v_cmd, math.sin(h) * v_cmd


# ======================================================================= the driver
class Driver:
    """Perception + a brain + the planner: drop-in replacement for the placeholder."""

    def __init__(self, sim, brain="predictive"):
        if sim.world.roadmap is None:
            raise ValueError("The planner drives the car on the street and town layouts.")
        self.sim = sim
        self.brain = make_brain(brain, sim) if isinstance(brain, str) else brain
        if config.PERCEPTION_SOURCE == "yolo":             # the car's own camera + YOLO + tracker
            from yolo_perception import YoloPerception
            self.perception = YoloPerception(sim)
        else:
            self.perception = Perception(sim)
        self.planner = Planner(sim)
        self.predictions = []
        self._lines = []

    def reset(self):
        sim = self.sim
        self.perception.reset()
        if hasattr(self.brain, "reset"):
            self.brain.reset()
        self.planner.reset(sim.world.route(sim.start, sim.goal), start=(sim.robot.x, sim.robot.y))
        self.predictions = []
        self._lines = []
        self._step = 0
        self._moving_until = {}                          # MOTION_GATE: track id -> time until it counts as moving
        self.gate_stats = [0, 0]                         # MOTION_GATE: predictions set to "stays put" / all

    def still_guard(self, tracks):
        """Someone standing still right now may simply STAY there, whatever the brain predicts
        (a learned brain often expects them to walk on, because most people who pause do).
        For each person slower than STILL_GUARD_SPEED the planner also gets a "stays put" path
        at their current position, so the car keeps PED_MARGIN from where they stand and never
        bets on them moving out of the way. Only the planner sees it: the brain's own predictions
        (and their ADE / FDE in the metrics) are unchanged."""
        from brains import Prediction, estimate_velocity
        mine = {pr.id: pr for pr in self.predictions}
        extra = []
        for tr in tracks.values():
            if math.hypot(*estimate_velocity(tr)) >= config.STILL_GUARD_SPEED:
                continue
            pr = mine.get(tr.id)
            if pr is not None and len(pr.xy) > 1 and np.ptp(pr.xy, axis=0).max() < 0.05:
                continue                                  # the brain already says they stay put
            extra.append(Prediction(tr.id, tr.radius, [0.0], [tr.position]))
        return extra

    def motion_gate(self, tracks, predictions, t):
        """(MOTION_GATE) A person counts as moving only if their track really moved more than MOTION_GATE_DIST m
        in the last MOTION_GATE_WINDOW s (and then for at least MOTION_GATE_HOLD s). For everyone else the
        prediction becomes "stays put": a learned brain otherwise predicts a slow drift for people standing
        still (dev runs: median 0.7 m in 3.2 s), and the car would not pass them. Tracks with less history than
        the window keep the brain's prediction."""
        from brains import Prediction
        out = []
        self.gate_stats[1] += len(predictions)
        for pr in predictions:
            tr = tracks.get(pr.id)
            h = getattr(tr, "history", None)
            if not h or len(h) < 2 or h[0][0] > t - config.MOTION_GATE_WINDOW + 1e-6:
                out.append(pr)
                continue
            past = h[0]
            for q in reversed(h):                        # the newest sample at least WINDOW s old
                if q[0] <= t - config.MOTION_GATE_WINDOW + 1e-6:
                    past = q
                    break
            x, y = h[-1][1], h[-1][2]
            if math.hypot(x - past[1], y - past[2]) > config.MOTION_GATE_DIST:
                self._moving_until[pr.id] = t + config.MOTION_GATE_HOLD
            if t < self._moving_until.get(pr.id, -1.0):
                out.append(pr)
                continue
            self.gate_stats[0] += 1
            out.append(Prediction(pr.id, pr.radius, pr.times, np.repeat([[x, y]], len(pr.times), axis=0), (0.0, 0.0)))
        return out

    def act(self, state):
        sim = self.sim
        tracks = self.perception.update()
        self.predictions = self.brain.predict(tracks, sim.t)
        if config.MOTION_GATE and self.brain.name in config.MOTION_GATE_BRAINS:
            self.predictions = self.motion_gate(tracks, self.predictions, sim.t)
        foot = sim.robot.footprint()
        gaps = [min(math.hypot(p.x - fx, p.y - fy) - fr for fx, fy, fr in foot) - p.radius
                for p in sim.peds if abs(p.x - sim.robot.x) < 6 and abs(p.y - sim.robot.y) < 6]
        self.planner._now_gap = min(gaps, default=math.inf)
        self.planner._tracks = tracks
        guard = self.still_guard(tracks) if config.STILL_GUARD else []
        vx, vy = self.planner.plan(self.predictions + guard, self.perception.vehicles)
        sim.drive_status = f"{self.brain.name}: {self.planner.status}"
        if sim.gui and config.SHOW_PLAN and self._step % config.SHOW_PLAN_EVERY == 0:
            self._draw()
        self._step += 1
        return vx, vy

    # ---------- GUI drawing ----------
    def _line(self, k, a, b, color, width=2.0):
        import pybullet as p
        while len(self._lines) <= k:
            self._lines.append(-1)
        self._lines[k] = p.addUserDebugLine(a, b, color, lineWidth=width, replaceItemUniqueId=self._lines[k])

    def _draw(self):
        z = 0.12
        k = 0
        hide = ([0, 0, -50], [0, 0, -50.01])
        # camera view: two edges of the cone
        cx, cy, h = self.perception.camera_pose()
        half = math.radians(config.PERCEPTION_FOV_DEG) / 2
        for side in (-1, 1):
            a = h + side * half
            self._line(k, [cx, cy, z], [cx + math.cos(a) * config.PERCEPTION_RANGE,
                                        cy + math.sin(a) * config.PERCEPTION_RANGE, z], [0.3, 0.7, 1.0], 1.5)
            k += 1
        # the chosen path (green)
        pts = self.planner.chosen_xy
        step = max(1, (len(pts) - 1) // 4)                   # 4 segments are enough to see it
        for i in range(0, len(pts) - 1, step):
            j = min(i + step, len(pts) - 1)
            self._line(k, [pts[i, 0], pts[i, 1], z], [pts[j, 0], pts[j, 1], z], [0.1, 0.85, 0.2], 4.0)
            k += 1
        # predicted paths of the people the car sees (orange), a short tick for standing people
        r = self.sim.robot
        near = sorted(self.predictions, key=lambda pr: math.hypot(pr.xy[0][0] - r.x, pr.xy[0][1] - r.y))
        for pr in near[:6]:
            a, b = pr.xy[0], pr.xy[-1]
            if np.hypot(*(b - a)) < 0.05:
                b = a + np.array([0.0, 0.3])
            self._line(k, [a[0], a[1], z + 1.9], [b[0], b[1], z + 1.9], [1.0, 0.55, 0.0], 3.0)
            k += 1
        for i in range(k, len(self._lines)):
            self._line(i, *hide, [0, 0, 0], 1.0)
