"""record_runs.py - drive runs and save EVERY step: what the car saw, what really happened, what it decided.

    python record_runs.py --tag dev_base --seeds 0-19 100-199 --brains predictive lstm --modes sim feet
    python record_runs.py --tag train_cam --seeds 5000-5199 --brains lstm --modes feet     # camera-track dataset
    python record_runs.py --tag dev_base --summary                                         # the table again

Used for (improvement plan, steps 1-4 and 7): finding out why runs fail, measuring the camera's real
errors, and recording real camera tracks to train the LSTM on. It changes nothing about how the car
drives: it only watches.

Seeds: only dev seeds (0-19, 100-199) and training seeds (5000-5199). Evaluation blocks (1000-1009,
2000-2019, 3000-3399) are refused - they are looked at once, after a freeze, by run_eval.py.

Safe to stop and restart: each run is written as soon as it finishes; finished runs are skipped.

Saved in run_data/<tag>/:
  runs.jsonl                one line per run: every metric (metrics.py), the camera's numbers, wall time
  rec/<mode>_<brain>_s<seed>_steps.csv.gz    the car every 0.1 s: pose, speed, planner status, lateral
                                             position, lane target, chosen speed, wait, who it reacts to
  rec/..._tracks.csv.gz     every track every 0.1 s: track id, the real person it follows, confirmed?,
                            the last raw measurement (camera / sensor), the Kalman estimate (position,
                            velocity), history length, seen this step?
  rec/..._people.csv.gz     every real person within 40 m every 0.1 s: true position, velocity, behaviour
  rec/..._preds.csv.gz      the brain's prediction for every track every 0.1 s, at 0.4, 0.8 ... 3.2 s ahead
"""
import argparse
import csv
import datetime
import gzip
import json
import math
import os
import time

import numpy as np

import config

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {"sim": {"PERCEPTION_SOURCE": "sim"},
         "feet": {"PERCEPTION_SOURCE": "yolo", "CAMERA_RANGE": "feet"},
         "depth": {"PERCEPTION_SOURCE": "yolo", "CAMERA_RANGE": "depth"}}
ALLOWED = [(0, 19), (100, 199), (5000, 5199)]
HORIZONS = [0.4 * k for k in range(1, 9)]                  # 0.4 ... 3.2 s
PEOPLE_RANGE = 40.0

STEP_COLS = ["t", "x", "y", "heading", "speed", "cmd_vx", "cmd_vy", "status", "s", "d", "d_target", "v_target",
             "wait", "stop_s", "reacting_track", "reacting_person", "n_tracks", "n_boxes", "min_gap"]
TRACK_COLS = ["t", "track", "person", "confirmed", "hits", "seen_now", "meas_t", "meas_x", "meas_y",
              "kf_x", "kf_y", "kf_vx", "kf_vy", "hist_len"]
PEOPLE_COLS = ["t", "person", "x", "y", "vx", "vy", "mode", "kind", "dist"]
PRED_COLS = ["t", "track", "person"] + [f"{a}{i}" for i in range(1, len(HORIZONS) + 1) for a in ("x", "y")]
_SIM = None


def parse_seeds(items, extra=()):
    seeds = []
    for it in items:
        if "-" in it:
            a, b = it.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(it))
    bad = [s for s in seeds if not any(lo <= s <= hi for lo, hi in ALLOWED) and s not in extra]
    if bad:
        raise SystemExit(f"seeds {bad[:5]}... are not dev (0-19, 100-199) or training (5000-5199) seeds - "
                         f"evaluation seeds are only run by run_eval.py after a freeze")
    return sorted(set(seeds))


def _r(v, n=3):
    if v is None:
        return ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return "" if not math.isfinite(v) else round(v, n)


def run_job(job):
    try:
        return _run_job(job)
    except Exception:
        import traceback
        return {"mode": job[0], "brain": job[1], "seed": job[2], "error": traceback.format_exc()}


def _run_job(job):
    mode, brain, seed, out_dir, settings = job
    global _SIM
    from make_run_dataset import apply_variation, seed_variation
    from metrics import EpisodeMetrics
    from planner import Driver
    from simulation import Simulation
    if brain == "lstm" and config.LSTM_BACKEND == "torch":
        import torch
        torch.set_num_threads(1)
    t0 = time.time()
    config.STOP_ON_COLLISION = False
    old = apply_variation(seed_variation(seed), "town")
    for k, v in list(MODES[mode].items()) + list(settings.items()):
        old.setdefault(k, getattr(config, k))
        setattr(config, k, v)
    steps, tracks, people, preds = [], [], [], []
    try:
        if _SIM is None:
            _SIM = Simulation(gui=False, layout="town", scenario="crossing", robot=True)
        sim = _SIM
        state = sim.reset(seed=seed)
        drv = Driver(sim, brain)
        drv.reset()
        rec = EpisodeMetrics(sim, drv)
        per = drv.perception
        camera = hasattr(per, "truth")                     # camera + YOLO perception
        while True:
            cmd = drv.act(state)                           # perception, prediction and planning for this step
            t, r, pl = sim.t, sim.robot, drv.planner
            truth = per.truth if camera else None
            pid_of = (lambda tid: truth.get(tid)) if camera else (lambda tid: tid)
            all_tr = per.all_tracks if camera else per.tracks
            foot = r.footprint()
            gaps = [min(math.hypot(p.x - fx, p.y - fy) - fr for fx, fy, fr in foot) - p.radius
                    for p in sim.peds if abs(p.x - r.x) < 8 and abs(p.y - r.y) < 8]
            steps.append([_r(t, 2), _r(r.x), _r(r.y), _r(r.heading, 4), _r(math.hypot(r.vx, r.vy)), _r(cmd[0]),
                          _r(cmd[1]), pl.status, _r(getattr(pl, "s", None), 2), _r(getattr(pl, "d", None)),
                          _r(pl.d_target, 2), _r(pl.v_target), _r(pl.wait, 1), _r(pl.stop_s, 2),
                          "" if pl.reacting_to is None else pl.reacting_to,
                          "" if pl.reacting_to is None else (pid_of(pl.reacting_to) if pid_of(pl.reacting_to) is not None else ""),
                          len(per.tracks), len(getattr(per, "last_boxes", []) or []), _r(min(gaps, default=math.inf))])
            seen = getattr(per, "visible", set())
            for tid, tr in all_tr.items():
                kf = tr.kf
                (kx, ky), (kvx, kvy) = (kf.position, kf.velocity) if kf is not None else (tr.position, (None, None))
                raw = tr.raw or (None, None, None)
                pid = pid_of(tid)
                tracks.append([_r(t, 2), tid, "" if pid is None else pid, int(getattr(tr, "confirmed", True)),
                               getattr(tr, "hits", ""), int(tid in seen), _r(raw[0], 2), _r(raw[1]), _r(raw[2]),
                               _r(kx), _r(ky), _r(kvx), _r(kvy), len(tr.history)])
            for p in sim.peds:
                dist = math.hypot(p.x - r.x, p.y - r.y)
                if dist <= PEOPLE_RANGE:
                    people.append([_r(t, 2), p.ped_id, _r(p.x), _r(p.y), _r(p.vx), _r(p.vy),
                                   getattr(p, "mode", ""), getattr(p, "kind", ""), _r(dist, 2)])
            for pr in drv.predictions:
                xy = pr.at(np.array(HORIZONS))
                pid = pid_of(pr.id)
                preds.append([_r(t, 2), pr.id, "" if pid is None else pid] + [_r(v) for v in xy.reshape(-1)])
            state, info = sim.step(*cmd)
            rec.step()
            if info["done"]:
                break
        row, crossers = rec.finish(info, brain)
        name = f"{mode}_{brain}_s{seed}"
        for suffix, cols, rows in (("steps", STEP_COLS, steps), ("tracks", TRACK_COLS, tracks),
                                   ("people", PEOPLE_COLS, people), ("preds", PRED_COLS, preds)):
            with gzip.open(os.path.join(out_dir, f"{name}_{suffix}.csv.gz"), "wt", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                w.writerows(rows)
        clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        clean = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in clean.items()}
        return {"mode": mode, "brain": brain, "seed": seed, "steps": len(steps), "wall_s": round(time.time() - t0, 2),
                "finished": datetime.datetime.now().isoformat(timespec="seconds"), "row": clean, "people": crossers,
                "files": name}
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                done[(r["mode"], r["brain"], int(r["seed"]))] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def summarize(out):
    done = load_done(os.path.join(out, "runs.jsonl"))
    lines = [f"RECORDED RUNS {os.path.basename(out)} - {len(done)} runs"]
    groups = sorted({(m, b) for m, b, s in done})
    for m, b in groups:
        rs = [r for (mm, bb, s), r in sorted(done.items()) if mm == m and bb == b]
        rows = [r["row"] for r in rs]
        fails = [r for r in rs if not r["row"]["success"]]
        lines.append(f"{m:5s} {b:10s} {len(rs):3d} runs | success {100 * np.mean([x['success'] for x in rows]):5.1f}% | "
                     f"touching a person {sum(1 for x in rows if (x['ped_collisions'] or 0) > 0):3d} | timeouts "
                     f"{sum(1 for x in rows if x['result'] == 'timeout'):3d} | cars hit "
                     f"{sum(1 for x in rows if (x['vehicle_collisions'] or 0) > 0)} | "
                     f"{np.mean([r['wall_s'] for r in rs]):.0f} s per run")
        for r in fails:
            x = r["row"]
            who = [f"{c['name']} {c['action']} gap {c['min_gap']:.2f}" for c in r["people"] if c["min_gap"] < 0.3]
            lines.append(f"      seed {r['seed']}: {x['result']}, touched {x['ped_collisions']}, stopped "
                         f"{x['time_stopped']} s, closest {x['min_gap']} | {', '.join(who) or '-'}")
    text = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", nargs="+", default=["0-19"])
    ap.add_argument("--brains", nargs="+", default=["predictive", "lstm"])
    ap.add_argument("--modes", nargs="+", default=["sim", "feet"], choices=list(MODES))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="change config.py settings for these runs, e.g. MOTION_GATE=True (saved in meta.json)")
    ap.add_argument("--diagnose-after", metavar="TAG", default=None,
                    help="replay seeds of a FINISHED, frozen evaluation (e.g. v6) with full step logs, to explain its "
                         "failures. Allowed only when every run of that evaluation is done and today's code is still "
                         "exactly as frozen; no --set (the replay must be the evaluated drive)")
    a = ap.parse_args()
    out = os.path.join(HERE, "run_data", a.tag)
    if a.summary:
        summarize(out)
        return
    extra = ()
    if a.diagnose_after:
        tag = a.diagnose_after
        frz = os.path.join(HERE, "frozen", f"freeze_{tag}.json")
        if not os.path.exists(frz):
            raise SystemExit(f"--diagnose-after: no {frz}")
        from freeze import changes_since
        if changes_since(tag):
            raise SystemExit(f"--diagnose-after: the code differs from freeze {tag} - the replay would not be its drive")
        if a.set:
            raise SystemExit("--diagnose-after: no --set (the replay must use the frozen settings)")
        ev = json.load(open(frz))["eval_seeds"]
        extra = tuple(range(ev["start"], ev["start"] + ev["count"]))
        runs = os.path.join(HERE, "run_data", tag, "runs.jsonl")
        n_done = sum(1 for _ in open(runs)) if os.path.exists(runs) else 0
        if n_done == 0:
            raise SystemExit(f"--diagnose-after: evaluation {tag} has no finished runs yet")
        print(f"diagnosis after evaluation {tag} ({n_done} runs finished; code exactly as frozen): "
              f"its seeds may be replayed - this changes none of its results")
    seeds = parse_seeds(a.seeds, extra)
    import ast
    settings = {}
    for item in a.set:
        k, v = item.split("=", 1)
        if not hasattr(config, k):
            raise SystemExit(f"--set: config.py has no setting {k}")
        try:
            settings[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            settings[k] = v
    rec_dir = os.path.join(out, "rec")
    os.makedirs(rec_dir, exist_ok=True)
    meta_path = os.path.join(out, "meta.json")
    if not os.path.exists(meta_path):
        from make_run_dataset import code_version, versions
        cv, hashes = code_version(HERE)
        json.dump({"tag": a.tag, "created": datetime.datetime.now().isoformat(timespec="seconds"),
                   "command": "python " + " ".join(__import__("sys").argv), "seeds": seeds, "brains": a.brains,
                   "modes": a.modes, "code_version": cv, "code_files_sha256": hashes, "versions": versions(),
                   "horizons_s": HORIZONS, "people_range_m": PEOPLE_RANGE, "settings": settings},
                  open(meta_path, "w"), indent=1)
    path = os.path.join(out, "runs.jsonl")
    done = load_done(path)
    order = [(m, b, s) for m in sorted(a.modes, key=lambda m: m != "sim") for s in seeds for b in a.brains]
    todo = [j for j in order if j not in done]
    print(f"{len(order)} runs, {len(order) - len(todo)} already recorded, {len(todo)} to go on {a.workers} workers. "
          f"Safe to stop (Ctrl+C) and run the same command again.")
    from multiprocessing import get_context
    walls = {m: [r["wall_s"] for (mm, b, s), r in done.items() if mm == m] for m in MODES}
    n = 0
    with open(path, "a") as f:
        for jobs, per_child in (([j for j in todo if j[0] == "sim"], None), ([j for j in todo if j[0] != "sim"], 1)):
            if not jobs:
                continue
            pool = get_context("spawn").Pool(a.workers, maxtasksperchild=per_child)
            try:
                for res in pool.imap_unordered(run_job, [j + (rec_dir, settings) for j in jobs]):
                    n += 1
                    if "error" in res:
                        with open(os.path.join(out, "errors.log"), "a") as ef:
                            ef.write(f"{datetime.datetime.now():%H:%M:%S} {res['mode']} {res['brain']} seed {res['seed']}\n"
                                     f"{res['error']}\n")
                        print(f"[{n}/{len(todo)}] {res['mode']} {res['brain']} seed {res['seed']}: ERROR (errors.log)")
                        continue
                    f.write(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
                    f.flush()
                    walls[res["mode"]].append(res["wall_s"])
                    left = todo[n:]
                    est = sum(np.mean(walls[m]) if walls[m] else 350.0 for m, b, s in left) / a.workers
                    x = res["row"]
                    print(f"[{n}/{len(todo)}] {time.strftime('%H:%M')} {res['mode']:5s} {res['brain']:10s} seed "
                          f"{res['seed']}: {x['result']}, touched {x['ped_collisions']}, {res['wall_s']:.0f} s | "
                          f"about {est / 3600:.1f} h left", flush=True)
            except KeyboardInterrupt:
                print("\nStopped - recorded runs are saved. Run the same command again to carry on.")
                pool.terminate()
                return
            pool.close()
            pool.join()
    summarize(out)


if __name__ == "__main__":
    main()
