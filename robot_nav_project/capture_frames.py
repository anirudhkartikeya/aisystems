"""capture_frames.py - save what the car's camera sees during a drive, with the truth, for tuning yolo_perception offline.

    python capture_frames.py --seeds 12 3 0                   # about 1-2 minutes per seed

The car drives the dataset scene of each seed (simulator positions, the LSTM brain) and every
`--every` control steps saves, in run_data/yolo_frames/s<seed>/:
    f<step>.jpg        the camera picture (exactly what YOLO gets in --perception yolo)
    f<step>_depth.png  the depth image in centimetres (16-bit PNG) - for testing a depth-camera option
    frames.json        per frame: time, camera eye / target / fov / size, every pedestrian's true
                       position, radius, ground height and visible box (from the segmentation image,
                       >= CAMERA_MIN_PIXELS visible pixels), and the robot's pose
Nothing here changes the project; the folder can be deleted after tuning.
"""
import argparse
import json
import math
import os

import numpy as np

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[12, 3, 0])
    ap.add_argument("--every", type=int, default=10, help="save one frame every N control steps (10 = once a second)")
    ap.add_argument("--brain", default="lstm")
    ap.add_argument("--out", default="run_data/yolo_frames")
    a = ap.parse_args()
    from PIL import Image

    from camera import RobotCamera, person_boxes
    from make_run_dataset import apply_variation, seed_variation
    from planner import Driver
    from simulation import Simulation
    from yolo_perception import GroundModel
    config.use_street_settings()
    config.STOP_ON_COLLISION = False
    cam = RobotCamera(gui=False)
    for seed in a.seeds:
        old = apply_variation(seed_variation(seed), "town")
        out = os.path.join(a.out, f"s{seed}")
        os.makedirs(out, exist_ok=True)
        sim = Simulation(gui=False, layout="town", scenario="crossing", robot=True)
        state = sim.reset(seed=seed)
        drv = Driver(sim, a.brain)
        drv.reset()
        ground = GroundModel(sim.world.roadmap)
        frames, k = [], 0
        while not sim.done:
            state, info = sim.step(*drv.act(state))
            k += 1
            if k % a.every:
                continue
            r = sim.robot
            sim.sync_visuals()                        # headless: move the 3-D people to where they are now
            rgb, depth, seg, cinfo = cam.capture(r)
            fx, fy = math.cos(r.heading), math.sin(r.heading)
            front = getattr(r, "front", None) or getattr(r, "length", 4.0) / 2
            h = config.CAMERA_MOUNT_HEIGHT
            eye = [r.x + fx * (front + 0.05), r.y + fy * (front + 0.05), h]
            target = [eye[0] + fx * 10, eye[1] + fy * 10, h]
            boxes = {pid: [x1, y1, x2, y2] for _, x1, y1, x2, y2, pid in person_boxes(seg, sim.peds)}
            peds = []
            for p in sim.peds:
                if math.hypot(p.x - eye[0], p.y - eye[1]) > 45:
                    continue
                peds.append({"id": p.ped_id, "x": round(p.x, 3), "y": round(p.y, 3), "radius": p.radius,
                             "kind": getattr(p, "kind", "adult"), "ground_z": ground.height(p.x, p.y),
                             "box": boxes.get(p.ped_id)})
            name = f"f{k:05d}"
            Image.fromarray(rgb).save(os.path.join(out, name + ".jpg"), quality=95)
            Image.fromarray(np.clip(depth * 100, 0, 65535).astype(np.uint16)).save(os.path.join(out, name + "_depth.png"))
            frames.append({"name": name, "t": round(sim.t, 2), "eye": eye, "target": target,
                           "fov": cinfo["fov"], "width": config.CAMERA_WIDTH, "height": config.CAMERA_HEIGHT_PX,
                           "robot": [r.x, r.y, r.heading], "peds": peds})
        json.dump({"seed": seed, "every": a.every, "curb_height": config.CURB_HEIGHT, "frames": frames},
                  open(os.path.join(out, "frames.json"), "w"))
        print(f"seed {seed}: {len(frames)} frames -> {out}/")
        for kk, v in old.items():
            setattr(config, kk, v)


if __name__ == "__main__":
    main()
