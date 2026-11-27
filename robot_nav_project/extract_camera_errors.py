"""extract_camera_errors.py - the car's REAL camera tracking errors, for training LSTM v4.

    python extract_camera_errors.py --tag train_cam          # -> run_data/train_cam/camera_errors.npz

Reads the step logs that record_runs.py wrote (camera only, training seeds 5000-5199). For every
confirmed track and every moment, the error is what the car believed (the Kalman estimate the LSTM
reads) minus where that person really was. It cuts these into 12-point windows, one point every
0.4 s (the LSTM's history, 4.4 s), keeping only windows where the track stays on the same person.
Each window is turned into the car's line of sight at its last point (x = away from the car,
y = sideways), so it can be put onto any training example whatever the direction, and it keeps the
distance to the car - camera error grows with distance.

Output (npz): err (N, 12, 2) along/across the line of sight (m), dist (N,) m, seed (N,), seen (N,)
share of the 12 points the camera saw that moment (the rest the track coasted).
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="train_cam")
ap.add_argument("--stride", type=float, default=0.8, help="s between window starts on one track")
a = ap.parse_args()
d = os.path.join("run_data", a.tag, "rec")
if not os.path.isdir(d):
    raise SystemExit(f"no {d}")
OBS, DT = 12, 0.4
K = int(round(DT / 0.1))
errs, dists, seeds, seens = [], [], [], []
files = sorted(glob.glob(os.path.join(d, "feet_*_tracks.csv.gz")))
for n, f in enumerate(files):
    seed = int(f.split("_s")[-1].split("_")[0])
    base = f[:-len("tracks.csv.gz")]
    truth = {}
    for r in csv.DictReader(gzip.open(base + "people.csv.gz", "rt")):
        truth[(int(round(float(r["t"]) * 10)), r["person"])] = (float(r["x"]), float(r["y"]))
    car = {}
    for r in csv.DictReader(gzip.open(base + "steps.csv.gz", "rt")):
        car[int(round(float(r["t"]) * 10))] = (float(r["x"]), float(r["y"]))
    tracks = {}
    for r in csv.DictReader(gzip.open(f, "rt")):
        if r["confirmed"] != "1" or r["person"] in ("", "None", "-1"):
            continue
        tracks.setdefault(r["track"], {})[int(round(float(r["t"]) * 10))] = (
            r["person"], float(r["kf_x"]), float(r["kf_y"]), r["seen_now"] == "1")
    for tid, pts in tracks.items():
        ticks = sorted(pts)
        last_start = None
        for t0 in ticks:
            if last_start is not None and t0 - last_start < a.stride * 10 - 1e-6:
                continue
            idx = [t0 + k * K for k in range(OBS)]
            if not all(i in pts for i in idx):
                continue
            pid = pts[idx[0]][0]
            if any(pts[i][0] != pid for i in idx) or not all((i, pid) in truth for i in idx):
                continue
            e = np.array([[pts[i][1] - truth[(i, pid)][0], pts[i][2] - truth[(i, pid)][1]] for i in idx])
            tx, ty = truth[(idx[-1], pid)]
            cx, cy = car.get(idx[-1], (tx, ty))
            dist = math.hypot(tx - cx, ty - cy)
            ux, uy = ((tx - cx) / dist, (ty - cy) / dist) if dist > 1e-6 else (1.0, 0.0)
            rot = np.stack([e[:, 0] * ux + e[:, 1] * uy, -e[:, 0] * uy + e[:, 1] * ux], axis=1)   # along, across
            errs.append(rot); dists.append(dist); seeds.append(seed)
            seens.append(np.mean([pts[i][3] for i in idx]))
            last_start = t0
    if n % 25 == 0:
        print(f"  {n + 1}/{len(files)} runs, {len(errs):,} windows")
err = np.array(errs, dtype=np.float32)
out = os.path.join("run_data", a.tag, "camera_errors.npz")
np.savez_compressed(out, err=err, dist=np.array(dists, np.float32), seed=np.array(seeds, np.int32),
                    seen=np.array(seens, np.float32))
last = np.hypot(err[:, -1, 0], err[:, -1, 1])
step = np.hypot(*np.diff(err, axis=1).transpose(2, 0, 1))
summary = {"windows": len(err), "runs": len(files), "last_point_error_m": {
    "median": round(float(np.median(last)), 3), "mean": round(float(last.mean()), 3),
    "p90": round(float(np.percentile(last, 90)), 3), "p99": round(float(np.percentile(last, 99)), 3)},
    "along_sd_m": round(float(err[:, -1, 0].std()), 3), "across_sd_m": round(float(err[:, -1, 1].std()), 3),
    "share_over_1m": round(float((last > 1.0).mean()), 4),
    "error_change_per_0.4s_median_m": round(float(np.median(step)), 3),
    "by_distance_median_m": {f"{lo}-{hi}": round(float(np.median(last[(np.array(dists) >= lo) & (np.array(dists) < hi)])), 3)
                             for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 40)) if ((np.array(dists) >= lo) & (np.array(dists) < hi)).any()},
    "seen_share_mean": round(float(np.mean(seens)), 3)}
json.dump(summary, open(out.replace(".npz", ".json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
print("saved", out)
