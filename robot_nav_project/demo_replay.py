"""demo_replay.py - a smooth, free-flowing demo of one drive: think first, then play it back in the window.

    python demo_replay.py --seed 12 --brain lstm               # the demo scene with the LSTM brain
    python demo_replay.py --seed 12 --brain reactive           # same scene, no prediction (hits P2)
    python demo_replay.py --seed 12 --brain lstm --lighting evening
    python demo_replay.py --seed 12 --brain lstm --fresh       # think again instead of using the saved drive

Why: in run_sim.py the car stops to think 10 times a second (perception, brain, ~150 planner paths), and
the window cannot draw while it thinks, so the picture stutters. Here the whole drive is first run
headless in a separate process (about 15-30 s; the car makes every decision exactly as in run_sim.py),
and its commands are saved in run_data/replays/. Then the SAME simulator replays the drive in the window
from the same seed with those commands - the simulator is deterministic, so it is the identical drive -
with nothing to think about, so it flows in real time. The orange predictions, the green planned path and
the status text are the ones the car really had. A saved drive plays at once the next time.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import config

HERE = os.path.dirname(os.path.abspath(__file__))


def setup(a):
    """the same settings as run_sim.py --dataset-scene"""
    config.LIGHTING = a.lighting
    config.PERCEPTION_SOURCE = a.perception
    from make_run_dataset import apply_variation, seed_variation
    config.use_street_settings()
    apply_variation(seed_variation(a.seed), "town")


def record(a, path):
    """headless: drive once with the real brain + planner, save every command and what the car believed"""
    setup(a)
    from planner import Driver
    from simulation import Simulation
    sim = Simulation(gui=False, layout="town", scenario="crossing", lighting=a.lighting)
    state = sim.reset(seed=a.seed)
    driver = Driver(sim, a.brain)
    driver.reset()
    steps, t0 = [], time.time()
    while True:
        vx, vy = driver.act(state)
        rec = {"c": [round(float(vx), 6), round(float(vy), 6)], "s": getattr(sim, "drive_status", "") or ""}
        if len(steps) % config.SHOW_PLAN_EVERY == 0:
            r = sim.robot
            near = sorted(driver.predictions, key=lambda pr: math.hypot(pr.xy[0][0] - r.x, pr.xy[0][1] - r.y))[:6]
            pts = driver.planner.chosen_xy
            k = max(1, (len(pts) - 1) // 4) if pts is not None and len(pts) > 1 else 1
            rec["p"] = [[round(float(v), 3) for v in (pr.xy[0][0], pr.xy[0][1], pr.xy[-1][0], pr.xy[-1][1])] for pr in near]
            rec["g"] = [[round(float(pts[i, 0]), 3), round(float(pts[i, 1]), 3)] for i in range(0, len(pts), k)] + \
                [[round(float(pts[-1, 0]), 3), round(float(pts[-1, 1]), 3)]] if pts is not None and len(pts) > 1 else []
            rec["v"] = [round(float(v), 4) for v in driver.perception.camera_pose()]
        state, info = sim.step(vx, vy)
        rec["r"] = [round(sim.robot.x, 4), round(sim.robot.y, 4)]
        steps.append(rec)
        if info["done"]:
            break
    out = {"seed": a.seed, "brain": a.brain, "lighting": a.lighting, "perception": a.perception,
           "result": info["result"], "time": round(info["time"], 1), "collisions": info.get("collisions"),
           "think_seconds": round(time.time() - t0, 1), "steps": steps}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f)
    sim.close()


def draw(p, lines, rec, z=0.12):
    """the same lines Driver._draw puts in the window: camera view, chosen path (green), predictions (orange)"""
    k = 0
    hide = ([0, 0, -50], [0, 0, -50.01])

    def line(a, b, color, width):
        nonlocal k
        while len(lines) <= k:
            lines.append(-1)
        lines[k] = p.addUserDebugLine(a, b, color, lineWidth=width, replaceItemUniqueId=lines[k])
        k += 1
    if "v" in rec:
        cx, cy, h = rec["v"]
        half = math.radians(config.PERCEPTION_FOV_DEG) / 2
        for side in (-1, 1):
            an = h + side * half
            line([cx, cy, z], [cx + math.cos(an) * config.PERCEPTION_RANGE, cy + math.sin(an) * config.PERCEPTION_RANGE, z],
                 [0.3, 0.7, 1.0], 1.5)
    g = rec.get("g", [])
    for i in range(len(g) - 1):
        line([g[i][0], g[i][1], z], [g[i + 1][0], g[i + 1][1], z], [0.1, 0.85, 0.2], 4.0)
    for ax, ay, bx, by in rec.get("p", []):
        if math.hypot(bx - ax, by - ay) < 0.05:
            bx, by = ax, ay + 0.3
        line([ax, ay, z + 1.9], [bx, by, z + 1.9], [1.0, 0.55, 0.0], 3.0)
    for i in range(k, len(lines)):
        lines[i] = p.addUserDebugLine(*hide, [0, 0, 0], 1.0, replaceItemUniqueId=lines[i])


def play(a, path):
    with open(path) as f:
        R = json.load(f)
    setup(a)
    config.SIM_SPEED = a.speed
    config.STOP_ON_COLLISION = True
    import pybullet as p
    size = os.environ.get("SYC_GUI_SIZE", "")              # e.g. 1512x950: a bigger window for screen recordings
    if "x" in size:
        w, h = size.lower().split("x", 1)
        _connect = p.connect

        def connect_sized(mode, *args, **kw):
            if mode == p.GUI:
                kw["options"] = (kw.get("options", "") + f" --width={int(w)} --height={int(h)}").strip()
            return _connect(mode, *args, **kw)
        p.connect = connect_sized
    from simulation import Simulation
    sim = Simulation(gui=True, layout="town", scenario="crossing", lighting=a.lighting)
    sim.reset(seed=a.seed)
    lines, worst = [], 0.0
    print(f"playing: {R['brain']} brain, seed {R['seed']}, {R['lighting']} - result {R['result']} at {R['time']} s")
    try:
        for i, rec in enumerate(R["steps"]):
            sim.drive_status = rec["s"]
            if "v" in rec and not a.no_lines:
                draw(p, lines, rec)
            _, info = sim.step(*rec["c"])
            worst = max(worst, math.hypot(sim.robot.x - rec["r"][0], sim.robot.y - rec["r"][1]))
            if info["done"]:
                break
    except p.error:
        print("Window closed.")
        return
    print(f"Result: {info['result']}  |  time {info['time']:.1f} s  |  collisions {info['collisions']}"
          + ("" if worst < 0.05 else f"  |  NOTE: replay drifted {worst:.2f} m from the recorded drive"))
    print("Close the PyBullet window to exit.")
    while p.isConnected():
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--brain", default="lstm", choices=["lstm", "predictive", "reactive"])
    ap.add_argument("--lighting", default="noon", choices=[k for k, v in config.LIGHTING_PRESETS.items() if not v.get("night")])
    ap.add_argument("--perception", default="sim", choices=["sim", "yolo"])
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time, 2 = twice as fast)")
    ap.add_argument("--fresh", action="store_true", help="think again even if this drive is saved")
    ap.add_argument("--no-lines", action="store_true", help="hide the prediction / path lines")
    ap.add_argument("--record-to", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.record_to:
        record(a, a.record_to)
        return
    path = os.path.join(HERE, "run_data", "replays", f"{a.brain}_{a.lighting}_{a.perception}_s{a.seed}.json")
    if a.fresh or not os.path.exists(path):
        print(f"thinking: driving seed {a.seed} with the {a.brain} brain headless (about 15-30 s"
              + (", several minutes with the camera" if a.perception == "yolo" else "") + ") ...", flush=True)
        args = [sys.executable, os.path.abspath(__file__), "--seed", str(a.seed), "--brain", a.brain,
                "--lighting", a.lighting, "--perception", a.perception, "--record-to", path]
        subprocess.run(args, check=True, cwd=HERE)
    play(a, path)


if __name__ == "__main__":
    main()
