"""camera_error_sources.py - where do the car's camera tracking errors come from?

    python camera_error_sources.py --tag train_cam        # the 200 recorded camera runs (training seeds)

For every confirmed track at every 0.1 s step: the error the car lives with (Kalman estimate minus where
the person really was) and, when the camera saw the person that step, the raw measurement's error.
Big errors (> 1 m) are split by cause:
  coasting      - the camera did not see the person this step; the track runs on its prediction
  ranging       - seen, and the measurement itself is > 1 m off (distance from the feet / head was wrong)
  filter lag    - seen, measurement good (< 0.5 m), but the Kalman estimate is > 1 m off (person changed speed)
  other         - seen, measurement 0.5-1 m off
and by distance, by side angle in the picture (edge of the picture = cut-off boxes) and by what the person
was doing. Writes run_data/<tag>/camera_error_sources.txt and .json.
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="train_cam")
a = ap.parse_args()
d = os.path.join("run_data", a.tag, "rec")
files = sorted(glob.glob(os.path.join(d, "feet_*_tracks.csv.gz")))
HALF_FOV_H = math.degrees(math.atan(math.tan(math.radians(30)) * 640 / 480))   # 60 deg vertical, 4:3 -> ~37.6 deg


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from csv.DictReader(f)


E = []          # per (step, track): err, meas_err or nan, seen, dist, bearing, mode, speed, accel
dup_moments = 0
moments = 0
for n, f in enumerate(files):
    base = f[:-len("tracks.csv.gz")]
    truth = {}
    for r in rows(base + "people.csv.gz"):
        truth[(round(float(r["t"]), 1), int(r["person"]))] = (float(r["x"]), float(r["y"]), float(r["vx"]), float(r["vy"]), r["mode"])
    car = {}
    for r in rows(base + "steps.csv.gz"):
        car[round(float(r["t"]), 1)] = (float(r["x"]), float(r["y"]), float(r["heading"]))
    per_t = defaultdict(list)
    for r in rows(f):
        if r["confirmed"] != "1" or r["person"] in ("", "None"):
            continue
        t = round(float(r["t"]), 1)
        p = int(float(r["person"]))
        tr = truth.get((t, p))
        c = car.get(t)
        if tr is None or c is None:
            continue
        kx, ky = float(r["kf_x"]), float(r["kf_y"])
        err = math.hypot(kx - tr[0], ky - tr[1])
        seen = r["seen_now"] == "1" and r["meas_t"] != "" and abs(float(r["meas_t"]) - t) < 1e-6
        merr = math.hypot(float(r["meas_x"]) - tr[0], float(r["meas_y"]) - tr[1]) if seen else math.nan
        dx, dy = tr[0] - c[0], tr[1] - c[1]
        dist = math.hypot(dx, dy)
        bearing = abs(math.degrees((math.atan2(dy, dx) - c[2] + math.pi) % (2 * math.pi) - math.pi))
        prev = truth.get((round(t - 0.5, 1), p))
        sp = math.hypot(tr[2], tr[3])
        dv = abs(sp - math.hypot(prev[2], prev[3])) if prev else 0.0
        along = dx * math.cos(c[2]) + dy * math.sin(c[2])
        inview = along > 2.25 and along < 30 and bearing < 0.95 * HALF_FOV_H
        per_t[(t, p)].append(len(E))
        E.append([err, merr, seen, dist, bearing, tr[4], sp, dv, inview, False])
    for idx in per_t.values():                      # 2+ tracks on one person: all but the closest are duplicates
        if len(idx) > 1:
            best = min(idx, key=lambda i: E[i][0])
            for i in idx:
                if i != best:
                    E[i][9] = True
    moments += len(per_t)
    dup_moments += sum(1 for v in per_t.values() if len(v) > 1)
    if (n + 1) % 50 == 0:
        print(f"  {n + 1}/{len(files)} runs read", flush=True)

err = np.array([e[0] for e in E]); merr = np.array([e[1] for e in E]); seen = np.array([e[2] for e in E])
dist = np.array([e[3] for e in E]); bear = np.array([e[4] for e in E]); mode = np.array([e[5] for e in E])
sp = np.array([e[6] for e in E]); dv = np.array([e[7] for e in E])
inview = np.array([e[8] for e in E]); dup = np.array([e[9] for e in E])
big = err > 1.0
cause = np.where(~seen, "coasting", np.where(merr > 1.0, "ranging", np.where(merr < 0.5, "filter lag", "other")))
L = [f"CAMERA ERROR SOURCES  ({a.tag}: {len(files)} runs, {len(err):,} track-moments of confirmed tracks)", ""]
L.append(f"Estimate error: median {np.median(err):.2f} m, mean {err.mean():.2f} m, 90% {np.percentile(err, 90):.2f} m; "
         f"over 1 m: {100 * big.mean():.1f}% of moments")
L.append(f"Camera saw the person in {100 * seen.mean():.1f}% of moments; raw measurement error when seen: "
         f"median {np.nanmedian(merr):.2f} m, 90% {np.nanpercentile(merr, 90):.2f} m")
L.append(f"Duplicate tracks (2+ confirmed tracks on one person at once): {100 * dup_moments / max(moments, 1):.1f}% of person-moments")
L.append("")
L.append("Big errors (> 1 m) by cause:")
cnt = Counter(cause[big])
for k in ("coasting", "ranging", "filter lag", "other"):
    L.append(f"  {k:10s} {100 * cnt[k] / max(big.sum(), 1):5.1f}%")
cb = big & ~seen
L.append(f"  coasting big errors: person OUT of the picture (beside / behind the car) {100 * (cb & ~inview).sum() / max(cb.sum(), 1):.0f}%, "
         f"in the picture but not detected {100 * (cb & inview).sum() / max(cb.sum(), 1):.0f}%")
L.append(f"  big errors on a DUPLICATE (ghost) track: {100 * (big & dup).sum() / max(big.sum(), 1):.0f}% of all big errors")
L.append(f"  without duplicate tracks: median {np.median(err[~dup]):.2f} m, over 1 m {100 * (err[~dup] > 1).mean():.1f}%; "
         f"in the picture and seen: median {np.median(err[seen & inview]):.2f} m, over 1 m {100 * (err[seen & inview] > 1).mean():.1f}%")
L.append("")
L.append("By distance from the car:   share of moments | median error | over 1 m | big-error causes (coast / ranging / lag)")
for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 25), (25, 60)):
    m = (dist >= lo) & (dist < hi)
    if m.sum() == 0:
        continue
    b = m & big
    c = Counter(cause[b])
    nb = max(b.sum(), 1)
    L.append(f"  {lo:2d}-{hi:<2d} m  {100 * m.mean():5.1f}% | {np.median(err[m]):5.2f} m | {100 * b.sum() / m.sum():5.1f}% | "
             f"{100 * c['coasting'] / nb:4.0f}% / {100 * c['ranging'] / nb:4.0f}% / {100 * c['filter lag'] / nb:4.0f}%")
L.append("")
L.append(f"By angle from straight ahead (picture half-width ~{HALF_FOV_H:.0f} deg):   median error | over 1 m | coasting share")
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 180)):
    m = (bear >= lo) & (bear < hi)
    if m.sum() == 0:
        continue
    L.append(f"  {lo:3d}-{hi:<3d} deg  {100 * m.mean():5.1f}% of moments | {np.median(err[m]):5.2f} m | "
             f"{100 * (err[m] > 1).mean():5.1f}% | {100 * (~seen[m]).mean():5.1f}%")
L.append("")
L.append("By what the person was doing:   share | median error | over 1 m")
for md in sorted(set(mode)):
    m = mode == md
    L.append(f"  {md:10s} {100 * m.mean():5.1f}% | {np.median(err[m]):5.2f} m | {100 * (err[m] > 1).mean():5.1f}%")
m = dv > 0.5
L.append(f"  changing speed (> 0.5 m/s in 0.5 s): {100 * m.mean():.1f}% of moments, median error {np.median(err[m]):.2f} m, "
         f"over 1 m {100 * (err[m] > 1).mean():.1f}%  (steady: {np.median(err[~m]):.2f} m, {100 * (err[~m] > 1).mean():.1f}%)")
out = "\n".join(L)
print(out)
with open(os.path.join("run_data", a.tag, "camera_error_sources.txt"), "w") as f:
    f.write(out + "\n")
