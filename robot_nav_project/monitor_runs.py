"""monitor_runs.py - run monitor for SEE YOU COMING (Milestone 6, signals S1-S5 of section 9.3).

Reads the per-run records the evaluation already writes (run_data/<tag>/runs.jsonl), groups them
by (perception mode, brain) and checks five signals against fixed thresholds. Prints OK / ALERT per
signal and exits with code 1 if any signal alerts, so it can run after every evaluation or in a cron job.

    python monitor_runs.py run_data/v5 --mode sim --brain lstm          # healthy reference
    python monitor_runs.py run_data/v5 --mode feet --brain lstm         # real condition change (camera)
    python monitor_runs.py run_data/v5 --mode sim --brain lstm --inject-stall 0.10 --inject-fde 1.6
                                                                          # injected failure: 10 % stalls, FDE x1.6
Thresholds (section 9.3):  S1 unsuccessful runs > 5 %   S2 runs touching a person > 5 %
                           S3 mean FDE > 1.5 m          S4 mean time stopped > 15 s or more than 2 % of runs stopped > 60 s
                           S5 camera: miss rate > 10 %, false boxes > 0.3 / frame, or perception > 400 ms / frame
A window needs at least 50 runs; with fewer the monitor says INSUFFICIENT instead of guessing.
"""
import argparse
import json
import os
import random
import sys

MIN_RUNS = 50
T = dict(fail=0.05, touch=0.05, fde=1.5, stopped=15.0, stuck_s=60.0, stuck_share=0.02, miss=0.10, false=0.3, ms=400.0)


def load(path):
    f = os.path.join(path, "runs.jsonl")
    return [json.loads(l) for l in open(f)]


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def check(rows):
    n = len(rows)
    R = [r["row"] for r in rows]
    out = []
    if n < MIN_RUNS:
        return [("ALL", "INSUFFICIENT", f"{n} runs, need {MIN_RUNS}")]
    fail = sum(1 for r in R if not r["success"]) / n
    touch = sum(1 for r in R if r["ped_collisions"] > 0) / n
    fde = mean([r["fde"] for r in R])
    stopped = mean([r["time_stopped"] for r in R])
    worst = max(r["time_stopped"] for r in R)
    stuck = sum(1 for r in R if r["time_stopped"] > T["stuck_s"]) / n
    out.append(("S1 unsuccessful runs", "ALERT" if fail > T["fail"] else "OK", f"{fail*100:.1f} % (trigger > {T['fail']*100:.0f} %)"))
    out.append(("S2 runs touching a person", "ALERT" if touch > T["touch"] else "OK", f"{touch*100:.1f} % (trigger > {T['touch']*100:.0f} %)"))
    out.append(("S3 mean prediction FDE", "ALERT" if fde and fde > T["fde"] else "OK", f"{fde:.3f} m (trigger > {T['fde']} m)"))
    bad = stopped > T["stopped"] or stuck > T["stuck_share"]
    out.append(("S4 time stopped", "ALERT" if bad else "OK", f"mean {stopped:.1f} s, {stuck*100:.0f} % of runs stopped > 60 s, worst {worst:.1f} s (trigger mean > 15 s or > 2 % stuck)"))
    cam = [r for r in R if r.get("cam_frames")]
    if cam:
        miss = mean([r["cam_miss_rate"] for r in cam])
        false = mean([r["cam_false_per_frame"] for r in cam])
        ms = mean([(r["cam_ms_render"] or 0) + (r["cam_ms_detect"] or 0) for r in cam])
        bad = miss > T["miss"] or false > T["false"] or ms > T["ms"]
        out.append(("S5 camera health", "ALERT" if bad else "OK",
                    f"miss {miss*100:.1f} %, false {false:.2f}/frame, {ms:.0f} ms/frame (trigger miss > 10 %, false > 0.3, > 400 ms)"))
    else:
        out.append(("S5 camera health", "N/A", "no camera in this mode"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--mode", default="sim")
    ap.add_argument("--brain", default="lstm")
    ap.add_argument("--inject-stall", type=float, default=0.0, help="share of runs turned into a stall (injected failure)")
    ap.add_argument("--inject-fde", type=float, default=1.0, help="multiply every FDE (injected drift)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [r for r in load(a.path) if r["mode"] == a.mode and r["brain"] == a.brain]
    if a.inject_stall or a.inject_fde != 1.0:
        rng = random.Random(a.seed)
        for r in rows:
            if rng.random() < a.inject_stall:
                r["row"].update(success=0, result="timeout", time_stopped=r["row"]["time_stopped"] + 80.0)
            if r["row"].get("fde") is not None:
                r["row"]["fde"] *= a.inject_fde
        print(f"[injected] stall share {a.inject_stall}, FDE x{a.inject_fde}")
    print(f"monitor: {a.path} mode={a.mode} brain={a.brain} runs={len(rows)}")
    alerts = 0
    for name, status, detail in check(rows):
        alerts += status == "ALERT"
        print(f"  [{status:^12}] {name}: {detail}")
    print("RESULT:", "ALERT - " + str(alerts) + " signal(s) over threshold" if alerts else "all signals within range")
    sys.exit(1 if alerts else 0)


if __name__ == "__main__":
    main()
