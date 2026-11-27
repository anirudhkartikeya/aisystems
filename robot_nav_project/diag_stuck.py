"""diag_stuck.py - why does the car stand still? (camera + YOLO perception)

    python diag_stuck.py --seed 12 --camera-range feet

Drives the dataset scene headless with --perception yolo. Each time the car has stood still for 8 s it
prints what it is waiting for: its status, every track near it (where the camera placed the person,
how, which real person it is and where they really are, what that person is doing), and stops after
3 such reports (or at the end of the run).
"""
import argparse
import math
from collections import deque

import numpy as np

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--brain", default="lstm")
    ap.add_argument("--camera-range", default="feet", choices=["feet", "depth"])
    ap.add_argument("--reports", type=int, default=3)
    a = ap.parse_args()
    from make_run_dataset import apply_variation, seed_variation
    from planner import Driver
    from simulation import Simulation
    config.PERCEPTION_SOURCE = "yolo"
    config.CAMERA_RANGE = a.camera_range
    config.STOP_ON_COLLISION = False
    config.use_street_settings()
    apply_variation(seed_variation(a.seed), "town")
    sim = Simulation(gui=False, layout="town", scenario="crossing", robot=True)
    state = sim.reset(seed=a.seed)
    drv = Driver(sim, a.brain)
    drv.reset()
    per = drv.perception
    stopped, reports, next_at = 0.0, 0, 8.0
    history = deque(maxlen=60)                     # the last 30 s, every 0.5 s
    k = 0
    while not sim.done:
        state, info = sim.step(*drv.act(state))
        r = sim.robot
        k += 1
        if k % 5 == 0:
            pl = drv.planner
            history.append((sim.t, pl.status, round(float(pl.d_target), 1), round(float(getattr(pl, "d", 0.0)), 2),
                            round(math.hypot(r.vx, r.vy), 2), per.truth.get(pl.reacting_to), round(pl.wait, 1)))
        stopped = stopped + config.CONTROL_DT if math.hypot(r.vx, r.vy) < 0.1 else 0.0
        if stopped < next_at:
            if stopped == 0.0:
                next_at = 8.0
            continue
        next_at += 15.0
        reports += 1
        pl = drv.planner
        print(f"\n=== t = {sim.t:.1f} s, stopped {stopped:.0f} s at ({r.x:.1f}, {r.y:.1f}) | status: '{pl.status}' | "
              f"reacting to track {pl.reacting_to} = person {per.truth.get(pl.reacting_to)} | stop line: {pl.stop_s}")
        by_id = {p.ped_id: p for p in sim.peds}
        for tid, tr in sorted(per.all_tracks.items()):
            x, y = tr.position
            if math.hypot(x - r.x, y - r.y) > 15:
                continue
            pid = per.truth.get(tid)
            p = by_id.get(pid)
            real = f"really at ({p.x:.2f}, {p.y:.2f}), {math.hypot(p.x - x, p.y - y):.2f} m off, mode '{getattr(p, 'mode', '?')}', " \
                   f"speed {math.hypot(p.vx, p.vy):.2f}" if p else "NO real person there (false track)"
            print(f"  track {tid} {'shown ' if tr.confirmed else 'hidden'} placed ({x:.2f}, {y:.2f}) seen {sim.t - tr.last_seen:.1f} s ago, "
                  f"hits {getattr(tr, 'hits', '?')} -> person {pid}: {real}")
        near = [p for p in sim.peds if math.hypot(p.x - r.x, p.y - r.y) < 12]
        dbg = getattr(pl, "debug", {}) or {}
        if "safe" in dbg:
            safe, keep = np.asarray(dbg["safe"]), np.asarray(dbg["keep"])
            offs = pl.offsets
            print(f"  lateral position d = {getattr(pl, 'd', float('nan')):.2f} m (0 = own lane, + = left), target {pl.d_target:.1f}, "
                  f"wait {pl.wait:.1f} s, conflict {dbg.get('conflict')}")
            vt = np.round(np.asarray(dbg["v_targets"]), 2)
            print(f"    speed options (m/s): {vt.tolist()} | chosen speed {pl.v_target:.2f}, lane target {pl.d_target:.2f} | "
                  f"VEH_MARGIN {config.VEH_MARGIN}, PED_MARGIN {config.PED_MARGIN}")
            cv, cp = np.asarray(dbg["c_veh"]), np.asarray(dbg["c_ped"])
            br, js = np.asarray(dbg["bad_road"]), np.asarray(dbg["junction_shift"])
            for i in range(len(offs)):
                if abs(offs[i]) > 2.0:
                    continue
                print(f"    offset {offs[i]:+5.2f}: safe {''.join('Y' if x else '.' for x in safe[i])} | "
                      f"allowed-row {bool(keep[i])} | bad road {''.join('X' if x else '.' for x in br[i])} | "
                      f"junction {''.join('X' if x else '.' for x in js[i])} | "
                      f"closest car per speed {np.round(cv[i], 2).tolist()} | closest person min {np.min(cp[i]):.2f}")
        for v in (sim.traffic.vehicles if sim.traffic else []):
            if v.active and math.hypot(v.x - r.x, v.y - r.y) < 20:
                print(f"  vehicle {v.id} at ({v.x:.1f}, {v.y:.1f}) heading {math.degrees(v.heading):.0f} deg, "
                      f"speed {v.v:.2f}, stopped for {v.stopped_for:.1f} s, yielding to {v.yield_to}, "
                      f"escort {v is sim.traffic.escort}")
        if sim.traffic is not None:
            print(f"  escort state: {sim.traffic.escort_state}")
        if reports == 1:
            print("  last 30 s (t, status, lane target, d, speed, reacting to person, wait):")
            for h in history:
                print("   ", h)
        print("  real people within 12 m: " + "; ".join(
            f"{p.ped_id} at ({p.x:.1f}, {p.y:.1f}) '{getattr(p, 'mode', '?')}'" for p in near))
        print(f"  boxes this frame: {[tuple(round(v) for v in b[:4]) for b in per.last_boxes]}")
        if reports >= a.reports:
            break
    print(f"\nend: t = {sim.t:.1f} s, result {sim.result}")


if __name__ == "__main__":
    main()
