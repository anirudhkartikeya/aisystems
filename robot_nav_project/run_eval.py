"""run_eval.py - the final evaluation: every brain x every perception mode on a frozen, fresh seed block.

    python freeze.py --tag v5 --eval-start 3200 --eval-count 100             # 1. freeze first (once)
    caffeinate -i python run_eval.py --tag v5 --workers 5
    python run_eval.py --tag v5 --summary                                      # tables again, no runs
    python freeze.py --check v5                                                # afterwards: proof

Perception modes (--modes):
    sim     simulator positions of people inside the camera cone + Kalman tracker (as in v4)
    feet    the car's camera -> YOLO (ONNX) -> distance from where the feet touch the ground
    depth   the car's camera -> YOLO (ONNX) -> distance from the depth image
Every brain drives exactly the same seeds in every mode, so all comparisons are paired.

Safe to stop and restart: every finished run is appended at once to run_data/<tag>/runs.jsonl
(one JSON line: all metrics, the scripted people, the camera measurements and the wall-clock time).
Running the same command again skips finished runs. Quick runs (sim) go first, then the camera runs,
seed by seed with all brains, so a stopped evaluation still has complete pairs.

Writes in run_data/<tag>/:  split.csv (seeds, written first)  manifest.json  runs.jsonl
                            summary.csv  paired.csv  timing.csv  report.txt  (after the runs / --summary)
"""
import argparse
import csv
import datetime
import json
import math
import os
import sys
import time

import numpy as np

import config

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {"sim": {"PERCEPTION_SOURCE": "sim"},
         "feet": {"PERCEPTION_SOURCE": "yolo", "CAMERA_RANGE": "feet"},
         "depth": {"PERCEPTION_SOURCE": "yolo", "CAMERA_RANGE": "depth"}}
MODE_TEXT = {"sim": "simulator positions", "feet": "camera + YOLO (feet)", "depth": "camera + YOLO (depth)"}
BRAIN_TEXT = {"reactive": "reactive", "predictive": "constant velocity", "lstm": "LSTM v3"}
_SIM = None


def run_job(job):
    """One run in a worker process: (mode, brain, seed) -> one result dict (or an error record)."""
    try:
        return _run_job(job)
    except Exception:
        import traceback
        return {"mode": job[0], "brain": job[1], "seed": job[2], "error": traceback.format_exc()}


def _run_job(job):
    mode, brain, seed = job
    global _SIM
    from make_run_dataset import apply_variation, seed_variation
    from metrics import EpisodeMetrics
    from planner import Driver
    from simulation import Simulation
    if brain == "lstm" and config.LSTM_BACKEND == "torch":
        import torch
        torch.set_num_threads(1)
    t0 = time.time()
    config.STOP_ON_COLLISION = False                     # keep driving after a contact: every person is tested
    old = apply_variation(seed_variation(seed), "town")
    for k, v in MODES[mode].items():
        old.setdefault(k, getattr(config, k))
        setattr(config, k, v)
    try:
        if _SIM is None:
            _SIM = Simulation(gui=False, layout="town", scenario="crossing", robot=True)
        sim = _SIM
        state = sim.reset(seed=seed)
        driver = Driver(sim, brain)
        driver.reset()
        rec = EpisodeMetrics(sim, driver)
        steps = 0
        while True:
            state, info = sim.step(*driver.act(state))
            rec.step()
            steps += 1
            if info["done"]:
                break
        row, people = rec.finish(info, brain)
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            if isinstance(v, float) and not math.isfinite(v):
                v = None
            clean[k] = v
        return {"mode": mode, "brain": brain, "seed": seed, "steps": steps, "wall_s": round(time.time() - t0, 2),
                "finished": datetime.datetime.now().isoformat(timespec="seconds"), "pid": os.getpid(),
                "row": clean, "people": people}
    finally:
        for k, v in old.items():
            setattr(config, k, v)


# ------------------------------------------------------------------ files
def folder(tag):
    return os.path.join(HERE, "run_data", tag)


def load_done(tag):
    path = os.path.join(folder(tag), "runs.jsonl")
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:           # a line cut off by a hard stop: run it again
                    continue
                out[(r["mode"], r["brain"], int(r["seed"]))] = r
    return out


def write_start_files(tag, seeds, split_name, args):
    from make_run_dataset import code_version, config_snapshot, sha256, versions
    out = folder(tag)
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "split.csv")
    if os.path.exists(sp):
        old = [int(r["seed"]) for r in csv.DictReader(open(sp))]
        if old != list(seeds):
            raise SystemExit(f"{sp} lists other seeds ({old[0]}-{old[-1]}); use the same --eval-start/--eval-count")
    else:
        with open(sp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "split"])
            w.writerows([s, split_name] for s in seeds)
    man_path = os.path.join(out, "manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    cv, hashes = code_version(HERE)
    if man and man.get("code_files_sha256") and man["code_files_sha256"] != hashes:
        changed = sorted(f for f in hashes if man["code_files_sha256"].get(f) != hashes[f])
        print(f"WARNING: code changed since this evaluation started: {', '.join(changed[:8])}")
    lstm_file = config.LSTM_MODEL if config.LSTM_BACKEND == "torch" else config.LSTM_ONNX
    models = {m: (sha256(os.path.join(HERE, m)) if os.path.exists(os.path.join(HERE, m)) else "missing")
              for m in (config.CAMERA_YOLO_MODEL, lstm_file)}
    man.update({
        "dataset": f"run_data/{tag}",
        "description": "Final evaluation: every brain x every perception mode (simulator positions, camera + YOLO "
                       "with feet-based distance, camera + YOLO with depth) on the same seeds.",
        "created": man.get("created") or datetime.datetime.now().isoformat(timespec="seconds"),
        "command": man.get("command") or "python " + " ".join(sys.argv),
        "code_version": cv, "code_files_sha256": hashes, "versions": versions(),
        "brains": args.brains, "modes": args.modes, "layout": "town", "scenario": "crossing",
        "seeds": {"dev": [], "eval": list(seeds)} if split_name == "eval" else {"dev": list(seeds), "eval": []},
        "models": models, "lstm_backend": config.LSTM_BACKEND, "workers": args.workers,
        "fixed_settings": {"STOP_ON_COLLISION": False, "CONTROL_DT_s": config.CONTROL_DT, "MAX_TIME_s": config.MAX_TIME},
        "mode_settings": MODES, "config": config_snapshot(),
    })
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1)


# ------------------------------------------------------------------ summary
def _f(v):
    return None if v is None else float(v)


def _mean(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else math.nan


def summarize(tag, brains, modes, seeds):
    from stats import p_text, paired_rate_diff, rate_ci, verdict
    done = load_done(tag)
    out = folder(tag)
    lines = [f"FINAL EVALUATION {tag} - {datetime.datetime.now():%Y-%m-%d %H:%M}",
             f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), brains {', '.join(brains)}, modes {', '.join(modes)}",
             f"finished runs: {len(done)} of {len(brains) * len(modes) * len(seeds)}", ""]
    summary, paired, timing = [], [], []
    for mode in modes:
        # only seeds that every brain finished in this mode: everything stays paired
        full = [s for s in seeds if all((mode, b, s) in done for b in brains)]
        if not full:
            continue
        lines.append(f"== {MODE_TEXT[mode]} - {len(full)} seeds with every brain finished")
        lines.append(f"  {'brain':18s} {'touch a person (exact 95%)':32s} {'success':>8s} {'goal':>6s} "
                     f"{'cars hit':>8s} {'gap m':>6s} {'correct':>9s} {'time s':>7s} {'wall s/run':>10s}")
        for b in brains:
            rr = [done[(mode, b, s)]["row"] for s in full]
            k = sum(1 for r in rr if (r["ped_collisions"] or 0) > 0)
            _, lo, hi = rate_ci(k, len(rr))
            corr = sum(r["correct_actions"] or 0 for r in rr)
            graded = sum(r["graded_people"] or 0 for r in rr)
            walls = [done[(mode, b, s)]["wall_s"] for s in full]
            row = {"mode": mode, "brain": b, "runs": len(rr), "runs_touching": k,
                   "touch_pct": round(100 * k / len(rr), 1), "touch_ci_lo": round(100 * lo, 1), "touch_ci_hi": round(100 * hi, 1),
                   "success_pct": round(100 * _mean([r["success"] for r in rr]), 1),
                   "goal_pct": round(100 * _mean([r["result"] == "goal" for r in rr]), 1),
                   "runs_hitting_cars": sum(1 for r in rr if (r["vehicle_collisions"] or 0) > 0),
                   "near_misses_per_run": round(_mean([r["near_misses"] for r in rr]), 2),
                   "closest_gap_m": round(_mean([r["min_gap"] for r in rr]), 3),
                   "correct_actions": f"{corr}/{graded}", "correct_pct": round(100 * corr / max(1, graded), 1),
                   "time_s": round(_mean([r["time"] for r in rr]), 1),
                   "time_stopped_s": round(_mean([r["time_stopped"] for r in rr]), 1),
                   "hard_brakes_per_run": round(_mean([r["hard_brakes"] for r in rr]), 2),
                   "ade_m": round(_mean([r["ade"] for r in rr]), 3), "fde_m": round(_mean([r["fde"] for r in rr]), 3),
                   "wall_s_per_run": round(_mean(walls), 1), "wall_h_total": round(sum(walls) / 3600, 2)}
            if mode != "sim":
                for c in ("cam_err_median", "cam_err_mean", "cam_err_p90", "cam_miss_rate", "cam_false_per_frame",
                          "cam_ms_render", "cam_ms_detect"):
                    row[c] = round(_mean([r.get(c) for r in rr]), 3)
            summary.append(row)
            lines.append(f"  {BRAIN_TEXT[b]:18s} {k:3d}/{len(rr):<4d} {row['touch_pct']:5.1f}% "
                         f"[{row['touch_ci_lo']:.1f}, {row['touch_ci_hi']:.1f}]{'':8s} {row['success_pct']:7.1f}% "
                         f"{row['goal_pct']:5.1f}% {row['runs_hitting_cars']:8d} {row['closest_gap_m']:6.2f} "
                         f"{row['correct_actions']:>9s} {row['time_s']:7.1f} {row['wall_s_per_run']:10.1f}")
            if mode != "sim":
                lines.append(f"  {'':18s} camera: position error median {row['cam_err_median']:.2f} m, mean "
                             f"{row['cam_err_mean']:.2f} m, 90% under {row['cam_err_p90']:.2f} m | missed "
                             f"{100 * row['cam_miss_rate']:.1f}% | {row['cam_false_per_frame']:.2f} false boxes/frame | "
                             f"{row['cam_ms_render']:.0f} ms render + {row['cam_ms_detect']:.0f} ms YOLO per frame")
        # paired: LSTM vs constant velocity (and vs reactive) on the same seeds
        for first, second in (("predictive", "lstm"), ("reactive", "lstm"), ("reactive", "predictive")):
            if first not in brains or second not in brains:
                continue
            for what, fn in (("runs touching a person", lambda r: int((r["ped_collisions"] or 0) > 0)),
                             ("runs NOT successful", lambda r: int(not r["success"]))):
                a = [fn(done[(mode, first, s)]["row"]) for s in full]
                b2 = [fn(done[(mode, second, s)]["row"]) for s in full]
                d = paired_rate_diff(a, b2)
                paired.append({"mode": mode, "measure": what, "first": first, "second": second, "seeds": len(full),
                               "first_pct": round(100 * sum(a) / len(a), 1), "second_pct": round(100 * sum(b2) / len(b2), 1),
                               "diff_points": round(100 * d["diff"], 1), "lo": round(100 * d["lo"], 1),
                               "hi": round(100 * d["hi"], 1), "p_mcnemar": round(d["p_mcnemar"], 4),
                               "only_first": d["only_first"], "only_second": d["only_second"],
                               "verdict": verdict(d["lo"], d["hi"])})
        lines.append("  paired (second minus first, same seeds; Newcombe interval, exact McNemar p):")
        for p_ in [q for q in paired if q["mode"] == mode]:
            lines.append(f"    {BRAIN_TEXT[p_['second']]} vs {BRAIN_TEXT[p_['first']]}, {p_['measure']}: "
                         f"{p_['second_pct']:.1f}% vs {p_['first_pct']:.1f}%, {p_['diff_points']:+.1f} points "
                         f"[{p_['lo']:+.1f}, {p_['hi']:+.1f}], p {p_text(p_['p_mcnemar'])} - {p_['verdict']}")
        lines.append("")
    # the camera's cost: the same brain with simulator positions vs with the camera
    if "sim" in modes and len(modes) > 1:
        lines.append("== what the camera costs (same brain, same seeds: camera mode minus simulator positions)")
        for mode in [m for m in modes if m != "sim"]:
            for b in brains:
                full = [s for s in seeds if (mode, b, s) in done and ("sim", b, s) in done]
                if not full:
                    continue
                a = [int((done[("sim", b, s)]["row"]["ped_collisions"] or 0) > 0) for s in full]
                c = [int((done[(mode, b, s)]["row"]["ped_collisions"] or 0) > 0) for s in full]
                d = paired_rate_diff(a, c)
                paired.append({"mode": f"{mode} vs sim", "measure": "runs touching a person", "first": f"{b} (sim)",
                               "second": f"{b} ({mode})", "seeds": len(full),
                               "first_pct": round(100 * sum(a) / len(a), 1), "second_pct": round(100 * sum(c) / len(c), 1),
                               "diff_points": round(100 * d["diff"], 1), "lo": round(100 * d["lo"], 1),
                               "hi": round(100 * d["hi"], 1), "p_mcnemar": round(d["p_mcnemar"], 4),
                               "only_first": d["only_first"], "only_second": d["only_second"],
                               "verdict": verdict(d["lo"], d["hi"])})
                lines.append(f"  {BRAIN_TEXT[b]:18s} {MODE_TEXT[mode]:24s}: {100 * sum(c) / len(c):5.1f}% vs "
                             f"{100 * sum(a) / len(a):5.1f}% with simulator positions, {100 * d['diff']:+.1f} points "
                             f"[{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}], p {p_text(d['p_mcnemar'])} ({len(full)} seeds)")
        lines.append("")
    # compute record
    lines.append("== compute (wall-clock time on this machine)")
    total = 0.0
    for mode in modes:
        for b in brains:
            rs = [r for (m, bb, s), r in done.items() if m == mode and bb == b]
            if not rs:
                continue
            w = [r["wall_s"] for r in rs]
            total += sum(w)
            timing.append({"mode": mode, "brain": b, "runs": len(rs), "wall_s_mean": round(_mean(w), 1),
                           "wall_s_min": round(min(w), 1), "wall_s_max": round(max(w), 1),
                           "wall_h_total": round(sum(w) / 3600, 2),
                           "sim_h_total": round(sum(r["row"]["time"] or 0 for r in rs) / 3600, 2)})
            lines.append(f"  {MODE_TEXT[mode]:24s} {BRAIN_TEXT[b]:18s} {len(rs):4d} runs, {_mean(w):6.1f} s per run "
                         f"(min {min(w):.0f}, max {max(w):.0f}), {sum(w) / 3600:5.2f} worker-hours, "
                         f"{sum(r['row']['time'] or 0 for r in rs) / 3600:5.2f} h simulated")
    if done:
        stamps = sorted(r["finished"] for r in done.values())
        lines.append(f"  total {total / 3600:.2f} worker-hours; first run finished {stamps[0]}, last {stamps[-1]}")
    for name, rows in (("summary.csv", summary), ("paired.csv", paired), ("timing.csv", timing)):
        if rows:
            cols = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
    text = "\n".join(lines)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved run_data/{tag}/report.txt, summary.csv, paired.csv, timing.csv")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--eval-start", type=int, help="first seed (default: from frozen/freeze_<tag>.json)")
    ap.add_argument("--eval-count", type=int)
    ap.add_argument("--brains", nargs="+", default=["reactive", "predictive", "lstm"])
    ap.add_argument("--modes", nargs="+", default=["sim", "feet", "depth"], choices=list(MODES))
    ap.add_argument("--workers", type=int, default=5, help="runs side by side (5 of 15 cores: the Mac stays usable)")
    ap.add_argument("--summary", action="store_true", help="no runs: rebuild the tables from runs.jsonl")
    ap.add_argument("--test", action="store_true",
                    help="a try-out without a freeze (dev seeds only, e.g. --tag try5 --eval-start 0 --eval-count 2)")
    args = ap.parse_args()

    frozen = os.path.join(HERE, "frozen", f"freeze_{args.tag}.json")
    if os.path.exists(frozen):
        rec = json.load(open(frozen))
        start = args.eval_start if args.eval_start is not None else rec["eval_seeds"]["start"]
        count = args.eval_count if args.eval_count is not None else rec["eval_seeds"]["count"]
        if (start, count) != (rec["eval_seeds"]["start"], rec["eval_seeds"]["count"]):
            raise SystemExit(f"the freeze {args.tag} is for seeds {rec['eval_seeds']['range']}, not {start}-{start + count - 1}")
    elif args.test:
        if args.eval_start is None or args.eval_count is None:
            raise SystemExit("--test needs --eval-start and --eval-count (dev seeds 0-19)")
        start, count = args.eval_start, args.eval_count
        if start + count > 20:
            raise SystemExit("--test is for dev seeds 0-19 only (fresh seeds are looked at once, after a freeze)")
    else:
        raise SystemExit(f"no frozen/freeze_{args.tag}.json - freeze first:  python freeze.py --tag {args.tag} "
                         f"--eval-start 3200 --eval-count 100   (or --test for a try-out on dev seeds)")
    seeds = list(range(start, start + count))
    if args.summary:
        summarize(args.tag, args.brains, args.modes, seeds)
        return

    if os.path.exists(frozen):                        # the code must be exactly as frozen (also when resuming)
        from freeze import changes_since
        changed = changes_since(args.tag)
        if changed:
            for c in changed:
                print("  CHANGED: " + c)
            raise SystemExit(f"The code, settings or model differ from freeze {args.tag} - not running.")
        print(f"Freeze {args.tag}: driving code, settings and LSTM model are exactly as frozen.")
    write_start_files(args.tag, seeds, "dev" if args.test else "eval", args)

    done = load_done(args.tag)
    order = []                                        # quick mode first; seed by seed with every brain
    for mode in sorted(args.modes, key=lambda m: m != "sim"):
        for s in seeds:
            for b in args.brains:
                order.append((mode, b, s))
    todo = [j for j in order if j not in done]
    print(f"{len(order)} runs in total, {len(order) - len(todo)} already finished, {len(todo)} to go "
          f"on {args.workers} workers. Safe to stop (Ctrl+C) and run the same command again.")
    if not todo:
        summarize(args.tag, args.brains, args.modes, seeds)
        return
    from multiprocessing import get_context
    path = os.path.join(folder(args.tag), "runs.jsonl")
    t0 = time.time()
    per_mode = {m: [r["wall_s"] for (mm, b, s), r in done.items() if mm == m] for m in MODES}
    count = {"n": 0}
    # simulator-position runs share worker processes (quick); every CAMERA run gets a fresh process
    # (maxtasksperchild=1): in the try-out a second camera run in the same process spent ~400 s outside
    # the camera itself - a fresh process per run also makes every run independent of the run before it
    phases = [([j for j in todo if j[0] == "sim"], None), ([j for j in todo if j[0] != "sim"], 1)]
    with open(path, "a") as f:
        for jobs, per_child in phases:
            if not jobs:
                continue
            pool = get_context("spawn").Pool(args.workers, maxtasksperchild=per_child)
            try:
                for res in pool.imap_unordered(run_job, jobs):
                    count["n"] += 1
                    n = count["n"]
                    if "error" in res:                # not saved as finished: the next start runs it again
                        with open(os.path.join(folder(args.tag), "errors.log"), "a") as ef:
                            ef.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {res['mode']} {res['brain']} "
                                     f"seed {res['seed']}\n{res['error']}\n")
                        print(f"[{n}/{len(todo)}] {res['mode']} {res['brain']} seed {res['seed']}: ERROR "
                              f"(see run_data/{args.tag}/errors.log) - it will run again next time", flush=True)
                        continue
                    f.write(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    per_mode[res["mode"]].append(res["wall_s"])
                    left = todo[n:]
                    est = sum(_mean(per_mode[m]) if per_mode[m] else 300.0 for m, b, s in left) / args.workers
                    r = res["row"]
                    print(f"[{n}/{len(todo)}] {time.strftime('%H:%M')} {res['mode']:5s} {res['brain']:10s} "
                          f"seed {res['seed']}: {r['result']}, people touched {r['ped_collisions']}, cars "
                          f"{r['vehicle_collisions']}, {r['time']} s driven, {res['wall_s']:.0f} s wall | about "
                          f"{est / 3600:.1f} h left", flush=True)
            except KeyboardInterrupt:
                print("\nStopped - finished runs are saved. Run the same command again to carry on.")
                pool.terminate()
                return
            pool.close()
            pool.join()
    man_path = os.path.join(folder(args.tag), "manifest.json")
    man = json.load(open(man_path))
    man["seconds_to_make"] = round(man.get("seconds_to_make", 0) + time.time() - t0, 1)
    man["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1)
    summarize(args.tag, args.brains, args.modes, seeds)


if __name__ == "__main__":
    main()
