"""freeze.py - lock the configuration BEFORE the fresh-seed evaluation, and prove later it was not changed.

    python freeze.py --tag v4 --eval-start 3000 --eval-count 200     # 1. freeze (before any fresh run)
    python make_run_dataset.py --brains reactive predictive lstm --tag v4 --eval-start 3000 --eval-count 200
    python freeze.py --check v4                                        # 2. after: was anything changed?

Writes frozen/freeze_<tag>.json (never overwritten):
  - SHA-256 of every .py file, split into DRIVING code (anything that can change a run's result) and
    analysis-only code (reports, pages, statistics - may still be improved after the freeze)
  - the full config.py snapshot (every UPPERCASE setting)
  - SHA-256 of the LSTM model file in config.LSTM_MODEL
  - the fresh seed block, which must never have been run before
  - python / numpy / pybullet / torch versions
--check compares today's files with the freeze and, if run_data/<tag>/manifest.json exists, checks that
the dataset was made by the frozen driving code, model and seed block. Exit code 1 if anything differs.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import sys

import config
from make_run_dataset import config_snapshot, versions

HERE = os.path.dirname(os.path.abspath(__file__))
# files that cannot change how a run drives (they only read results, train models or make reports)
ANALYSIS_ONLY = {
    "analyze_runs.py", "analyze_yolo.py", "brain_pages.py", "check_run_dataset.py", "diagnose_contacts.py",
    "evaluate.py", "explain_lstm.py", "explain_yolo_lime.py", "find_jitter.py", "freeze.py", "health_check.py",
    "make_data.py", "make_yolo_data.py", "reproduce_run.py", "run_report.py", "stats.py",
    "test_near_miss.py", "train_lstm.py", "train_yolo.py", "export_onnx.py", "yolo_onnx.py", "detect.py",
    "analyze_yolo.py", "diag_stuck.py", "capture_frames.py", "tune_yolo_range.py",
    "record_runs.py", "extract_camera_errors.py",          # dev / training recordings only (run_eval.py does the evaluation)
}   # (roadmap.py is the town's road map - it DOES drive; freeze_v4.json listed it here by mistake, check() handles that)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_hashes():
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(HERE, "*.py")))
    driving = {f: sha(os.path.join(HERE, f)) for f in files if f not in ANALYSIS_ONLY}
    analysis = {f: sha(os.path.join(HERE, f)) for f in files if f in ANALYSIS_ONLY}
    return driving, analysis


def seeds_already_used(start, count):
    """any seed of the block that appears in an existing run dataset or stress test -> not fresh"""
    block = set(range(start, start + count))
    used = {}
    for path in glob.glob(os.path.join(HERE, "run_data", "*", "split.csv")) + \
            glob.glob(os.path.join(HERE, "run_data", "*", "stress_runs.csv")):
        try:
            import csv
            with open(path) as f:
                seen = {int(r["seed"]) for r in csv.DictReader(f)}
        except Exception:
            continue
        hit = sorted(block & seen)
        if hit:
            used[os.path.relpath(path, HERE)] = hit[:5] + (["..."] if len(hit) > 5 else [])
    return used


def freeze(tag, start, count):
    os.makedirs(os.path.join(HERE, "frozen"), exist_ok=True)
    path = os.path.join(HERE, "frozen", f"freeze_{tag}.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} already exists - a freeze is never overwritten (use a new --tag)")
    if os.path.exists(os.path.join(HERE, "run_data", tag)):
        raise SystemExit(f"run_data/{tag} already exists - freeze BEFORE making the dataset")
    used = seeds_already_used(start, count)
    if used:
        raise SystemExit(f"seeds {start}-{start + count - 1} are not fresh, already run in: {used}")
    driving, analysis = code_hashes()
    model = os.path.join(HERE, config.LSTM_MODEL)
    rec = {"tag": tag, "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "eval_seeds": {"start": start, "count": count, "range": f"{start}-{start + count - 1}"},
           "lstm_model": {"path": config.LSTM_MODEL, "sha256": sha(model) if os.path.exists(model) else "missing"},
           "driving_code_sha256": driving, "analysis_code_sha256": analysis,
           "config": config_snapshot(), "versions": versions(),
           "rule": "No driving code, config value or model may change between this freeze and the end of the "
                   f"evaluation on seeds {start}-{start + count - 1}. Those seeds are looked at once."}
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"Frozen: {path}")
    print(f"  {len(driving)} driving files, {len(analysis)} analysis-only files, {len(rec['config'])} config settings")
    print(f"  LSTM model {config.LSTM_MODEL} sha256 {rec['lstm_model']['sha256'][:12]}...")
    print(f"  fresh eval seeds {rec['eval_seeds']['range']} (none used before)")
    print(f"Next: python make_run_dataset.py --brains reactive predictive lstm --tag {tag} "
          f"--eval-start {start} --eval-count {count}")
    print(f"  or, with the camera modes: caffeinate -i python run_eval.py --tag {tag} --workers 5")


def changes_since(tag):
    """What differs today from frozen/freeze_<tag>.json: driving code, config, LSTM model (a list of lines)."""
    rec = json.load(open(os.path.join(HERE, "frozen", f"freeze_{tag}.json")))
    driving, _ = code_hashes()
    changed = []
    frozen_all = {**rec["analysis_code_sha256"], **rec["driving_code_sha256"]}
    frozen_driving = {f: h for f, h in frozen_all.items() if f not in ANALYSIS_ONLY}
    for f, h in frozen_driving.items():
        if f not in driving:
            changed.append(f"driving file removed: {f}")
        elif driving[f] != h:
            changed.append(f"driving file changed: {f}")
    for f in driving:
        if f not in frozen_driving:
            changed.append(f"new driving file: {f}")
    now_cfg = json.loads(json.dumps(config_snapshot()))
    for k, v in rec["config"].items():
        if now_cfg.get(k) != v:
            changed.append(f"config changed: {k} {v!r} -> {now_cfg.get(k)!r}")
    for k in now_cfg:
        if k not in rec["config"]:
            changed.append(f"new config setting: {k} = {now_cfg[k]!r}")
    model = os.path.join(HERE, rec["lstm_model"]["path"])
    if (sha(model) if os.path.exists(model) else "missing") != rec["lstm_model"]["sha256"]:
        changed.append(f"LSTM model changed: {rec['lstm_model']['path']}")
    return changed


def check(tag):
    path = os.path.join(HERE, "frozen", f"freeze_{tag}.json")
    rec = json.load(open(path))
    driving, analysis = code_hashes()
    changed, problems, notes = [], [], []                    # changed: today's code vs the freeze
    frozen_all = {**rec["analysis_code_sha256"], **rec["driving_code_sha256"]}
    frozen_driving = {f: h for f, h in frozen_all.items() if f not in ANALYSIS_ONLY}   # today's split
    for f, h in frozen_driving.items():
        if f not in driving:
            changed.append(f"driving file removed: {f}")
        elif driving[f] != h:
            changed.append(f"driving file changed: {f}")
    for f in driving:
        if f not in frozen_driving:
            changed.append(f"new driving file: {f}")
    now_cfg = json.loads(json.dumps(config_snapshot()))   # same JSON form as the saved snapshot
    for k, v in rec["config"].items():
        if now_cfg.get(k) != v:
            changed.append(f"config changed: {k} {v!r} -> {now_cfg.get(k)!r}")
    for k in now_cfg:
        if k not in rec["config"]:
            changed.append(f"new config setting: {k} = {now_cfg[k]!r}")
    model = os.path.join(HERE, rec["lstm_model"]["path"])
    if (sha(model) if os.path.exists(model) else "missing") != rec["lstm_model"]["sha256"]:
        changed.append(f"LSTM model changed: {rec['lstm_model']['path']}")
    for f, h in frozen_all.items():
        if f in ANALYSIS_ONLY and analysis.get(f) != h:
            notes.append(f"analysis-only file changed (allowed, does not change runs): {f}")
    man_path = os.path.join(HERE, "run_data", tag, "manifest.json")
    made_ok = None
    if os.path.exists(man_path):
        man = json.load(open(man_path))
        made = man.get("code_files_sha256", {})
        for f, h in frozen_driving.items():
            if f in made and made[f] != h:
                problems.append(f"run_data/{tag} was made with a different {f}")
        ev = man.get("seeds", {}).get("eval", [])
        want = list(range(rec["eval_seeds"]["start"], rec["eval_seeds"]["start"] + rec["eval_seeds"]["count"]))
        if ev != want:
            problems.append(f"run_data/{tag} eval seeds differ from the frozen block {rec['eval_seeds']['range']}")
        mm = man.get("models", {})
        if mm and rec["lstm_model"]["sha256"] not in mm.values():
            problems.append(f"run_data/{tag} used a different LSTM model file")
        if man.get("created", "") < rec["frozen_at"]:
            problems.append(f"run_data/{tag} was made BEFORE the freeze ({man.get('created')} < {rec['frozen_at']})")
        made_ok = not problems
        notes.append(f"run_data/{tag} checked against the freeze ({len(ev)} eval seeds, made {man.get('created')})")
    else:
        notes.append(f"run_data/{tag} not made yet - only the code, config and model were checked")
    print(f"Freeze check for {tag} (frozen {rec['frozen_at']}, eval seeds {rec['eval_seeds']['range']}):")
    for n in notes:
        print("  note: " + n)
    if made_ok is not None:                                  # the evaluation exists: is IT from the frozen setup?
        for p_ in problems:
            print("  PROBLEM: " + p_)
        if not made_ok:
            print(f"RESULT: NOT FROZEN - run_data/{tag} does not come from the frozen configuration")
            return 1
        print(f"RESULT: OK - run_data/{tag} was made by exactly the frozen driving code, config, LSTM model and seeds")
        if changed:
            print(f"  Changed SINCE the evaluation (does not affect run_data/{tag}; a new evaluation needs a new "
                  f"freeze and a new seed block):")
            for c in changed:
                print("    " + c)
        return 0
    if changed:                                              # not made yet: nothing may have changed
        for c in changed:
            print("  CHANGED: " + c)
        print("RESULT: NOT FROZEN - the code changed after the freeze; make a new freeze before the evaluation")
        return 1
    print("RESULT: OK - driving code, config and LSTM model are exactly as frozen")
    return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", help="name of the evaluation (dataset run_data/<tag>)")
    ap.add_argument("--eval-start", type=int, default=3000)
    ap.add_argument("--eval-count", type=int, default=200)
    ap.add_argument("--check", metavar="TAG", help="compare today's code / config / model with frozen/freeze_TAG.json")
    a = ap.parse_args()
    if a.check:
        sys.exit(check(a.check))
    if not a.tag:
        raise SystemExit("give --tag (to freeze) or --check TAG")
    if a.tag in ("street", "town") or a.tag.startswith("stress"):
        raise SystemExit("choose a dataset-style tag such as v4")
    freeze(a.tag, a.eval_start, a.eval_count)
