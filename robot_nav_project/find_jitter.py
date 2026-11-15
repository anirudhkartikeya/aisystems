"""find_jitter.py - where does the car drive jerkily? Measured, not judged by eye.

    python find_jitter.py --brain lstm --seeds 3
    python find_jitter.py --brain predictive --seeds 0 1 2 3 4
    python find_jitter.py --brain lstm --split dev              # all dev seeds of run_data/v3

Drives the normal scene (today's settings, no window) and records every 0.1 s: speed, turn rate,
the lane position the planner is aiming for, and the planner's status text. Then it counts:

  steering wobble   the turn rate swings from one side to the other and back within 1.5 s
                    (left-right-left), each swing at least 0.12 rad/s (about 7 deg/s)
  target flips      the planner moves the lane position it aims for one way, and back the other
                    way within 1.5 s (it can't make up its mind)
  speed pumping     the car slows by more than 0.4 m/s, speeds up, and slows again within 3 s
  status flicker    the status text changes 4+ times within 2 s

For each event: time, what the planner was doing, the nearest scripted person and the gap.
Writes run_data/jitter/<brain>_seed<seed>.png (speed, turn rate, lane target; events marked)
and run_data/jitter/jitter.csv, and prints a per-run summary - the numbers to compare before
and after a fix.
"""
import argparse
import ast
import csv
import math
import os

import numpy as np

import config


def drive(brain, seed, settings, layout="town", scenario="crossing"):
    config.STOP_ON_COLLISION = False
    from make_run_dataset import apply_variation, seed_variation
    from metrics import surface_gap
    from planner import Driver
    from simulation import Simulation
    old = apply_variation(seed_variation(seed), layout)
    for k, v in settings.items():
        old.setdefault(k, getattr(config, k))
        setattr(config, k, v)
    try:
        sim = Simulation(gui=False, layout=layout, scenario=scenario, robot=True)
        state = sim.reset(seed=seed)
        driver = Driver(sim, brain)
        driver.reset()
        names = {log["ped_id"]: log["name"] for log in sim.crosser_log}
        rows, prev_h = [], None
        info = {"done": False}
        while not info["done"]:
            state, info = sim.step(*driver.act(state))
            r = sim.robot
            foot = r.footprint()
            near, gap = "-", math.inf
            for p in sim.peds:
                if p.ped_id in names:
                    g = surface_gap(foot, p.x, p.y, p.radius)
                    if g < gap:
                        near, gap = names[p.ped_id], g
            h = r.heading
            yaw = 0.0 if prev_h is None else ((h - prev_h + math.pi) % (2 * math.pi) - math.pi) / config.CONTROL_DT
            prev_h = h
            pl = driver.planner
            rows.append({"t": round(sim.t, 2), "v": math.hypot(r.vx, r.vy), "yaw": yaw,
                         "d_target": float(pl.d_target), "status": pl.status,
                         "near": near, "gap": gap, "x": r.x, "y": r.y})
        return rows, info.get("result", "?")
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def find_events(rows):
    dt = config.CONTROL_DT
    t = np.array([r["t"] for r in rows])
    v = np.array([r["v"] for r in rows])
    yaw = np.array([r["yaw"] for r in rows])
    dtar = np.array([r["d_target"] for r in rows])
    events = []

    def add(kind, i, detail):
        r = rows[i]
        events.append({"kind": kind, "t": r["t"], "status": r["status"], "near": r["near"],
                       "gap": round(r["gap"], 2) if math.isfinite(r["gap"]) else "", "detail": detail})

    # steering wobble: sign changes of the turn rate (ignoring small ones), 2 within 1.5 s
    big = np.where(np.abs(yaw) >= 0.12)[0]
    swings, last_sign = [], 0
    for i in big:
        s = 1 if yaw[i] > 0 else -1
        if s != last_sign:
            if last_sign != 0:
                swings.append(i)
            last_sign = s
    k = 0
    while k + 1 < len(swings):
        if t[swings[k + 1]] - t[swings[k]] <= 1.5:
            add("steering wobble", swings[k], f"turn rate flips at {t[swings[k]]:.1f} and {t[swings[k + 1]]:.1f} s")
            k += 2
        else:
            k += 1
    # target flips: the lane target moves one way and then back the other way within 1.5 s
    # (a steady move in one direction, e.g. 0 -> -1 -> -2, is not a flip)
    ch = np.where(np.abs(np.diff(dtar)) > 0.05)[0] + 1
    k = 0
    while k + 1 < len(ch):
        i, j = ch[k], ch[k + 1]
        if t[j] - t[i] <= 1.5 and (dtar[i] - dtar[i - 1]) * (dtar[j] - dtar[j - 1]) < 0:
            add("target flip", i, f"lane target {dtar[i - 1]:+.1f} -> {dtar[i]:+.1f} -> {dtar[j]:+.1f} m")
            k += 2
        else:
            k += 1
    # speed pumping: slow (>0.4), speed up (>0.4), slow (>0.4) inside 3 s
    n3 = int(3.0 / dt)
    i = 0
    while i < len(v) - n3:
        w = v[i:i + n3]
        a = int(np.argmin(w))
        if w[0] - w[a] > 0.4 and a + 2 < n3:
            b = a + int(np.argmax(w[a:]))
            if w[b] - w[a] > 0.4 and b + 1 < n3 and w[b] - w[b:].min() > 0.4:
                add("speed pumping", i + a, f"speed {w[0]:.1f} -> {w[a]:.1f} -> {w[b]:.1f} -> {w[b:].min():.1f} m/s")
                i += n3
                continue
        i += 5
    # status flicker
    st = [r["status"] for r in rows]
    chs = [i for i in range(1, len(st)) if st[i] != st[i - 1]]
    k = 0
    while k + 3 < len(chs):
        if t[chs[k + 3]] - t[chs[k]] <= 2.0:
            seq = " > ".join(st[c] for c in chs[k:k + 4])
            add("status flicker", chs[k], seq[:110])
            k += 4
        else:
            k += 1
    return sorted(events, key=lambda e: e["t"])


def chart(rows, events, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                  # noqa: BLE001 - the chart is optional
        return
    t = [r["t"] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(15, 7.5), sharex=True)
    ax[0].plot(t, [r["v"] for r in rows], color="#2471a3"); ax[0].set_ylabel("speed (m/s)")
    ax[1].plot(t, [r["yaw"] for r in rows], color="#af601a"); ax[1].set_ylabel("turn rate (rad/s)")
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[2].step(t, [r["d_target"] for r in rows], color="#229954", where="post"); ax[2].set_ylabel("lane target (m)")
    colors = {"steering wobble": "#c0392b", "target flip": "#8e44ad", "speed pumping": "#d68910", "status flicker": "#7f8c8d"}
    for e in events:
        for a in ax:
            a.axvline(e["t"], color=colors[e["kind"]], alpha=0.35, lw=2)
    for kind, c in colors.items():
        ax[0].plot([], [], color=c, lw=3, alpha=0.5, label=kind)
    ax[0].legend(ncol=4, fontsize=8, loc="upper right")
    ax[2].set_xlabel("time (s)")
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="lstm")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--split", choices=["dev", "eval"], default=None, help="all seeds of this split of run_data/v3")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="run_data/jitter")
    args = ap.parse_args()
    config.use_street_settings()
    settings = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            settings[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            settings[k] = v
    seeds = args.seeds
    if args.split:
        with open("run_data/v3/split.csv") as f:
            seeds = sorted(int(r["seed"]) for r in csv.DictReader(f) if r["split"] == args.split)
    seeds = seeds or [3]
    os.makedirs(args.out, exist_ok=True)
    all_ev, totals, summary = [], {}, []
    for s in seeds:
        rows, result = drive(args.brain, s, settings)
        ev = find_events(rows)
        counts = {}
        for e in ev:
            counts[e["kind"]] = counts.get(e["kind"], 0) + 1
            totals[e["kind"]] = totals.get(e["kind"], 0) + 1
            all_ev.append(dict(brain=args.brain, seed=s, **e))
        yaw = np.array([r["yaw"] for r in rows]); v = np.array([r["v"] for r in rows])
        rough = float(np.abs(np.diff(yaw)).mean() / config.CONTROL_DT)          # mean |yaw acceleration|
        jerk = float(np.abs(np.diff(v, 2)).mean() / config.CONTROL_DT ** 2)     # mean |jerk|
        gaps = np.array([r["gap"] for r in rows])
        closest = float(gaps.min())
        peak = float(np.abs(yaw).max())
        summary.append((s, result, len(ev), closest, peak, rough, jerk))
        print(f"\nseed {s}: {result}, {rows[-1]['t']:.0f} s, closest to a scripted person {closest:.2f} m, "
              f"sharpest turn {peak:.2f} rad/s | " +
              (", ".join(f"{k} {n}" for k, n in counts.items()) or "no jerky moments") +
              f" | steering roughness {rough:.3f} rad/s2, speed jerk {jerk:.2f} m/s3", flush=True)
        for e in ev:
            print(f"   t={e['t']:6.1f}  {e['kind']:15s} [{e['status']}] near {e['near']} gap {e['gap']} | {e['detail']}")
        chart(rows, ev, os.path.join(args.out, f"{args.brain}_seed{s}.png"),
              f"{args.brain} brain, seed {s}: {result} ({len(ev)} jerky moments)")
    if all_ev:
        with open(os.path.join(args.out, "jitter.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_ev[0]))
            w.writeheader(); w.writerows(all_ev)
    print(f"\nTOTAL over {len(seeds)} run(s), {args.brain}" + (f", {settings}" if settings else "") + ": " +
          (", ".join(f"{k} {n}" for k, n in sorted(totals.items())) or "no jerky moments"))
    if summary:
        m = np.array([x[2:] for x in summary], float)
        print(f"per run: {m[:, 0].mean():.1f} jerky moments | closest gap {m[:, 1].min():.2f} m (worst run) | "
              f"sharpest turn {m[:, 2].mean():.2f} rad/s | steering roughness {m[:, 3].mean():.3f} | speed jerk {m[:, 4].mean():.2f}")
    print(f"Charts and jitter.csv in {args.out}/")


if __name__ == "__main__":
    main()
