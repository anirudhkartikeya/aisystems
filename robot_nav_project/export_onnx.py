"""export_onnx.py - export the LSTM brain and the YOLO detector to ONNX, and PROVE they still give the same answers.

    pip install onnx onnxruntime onnxscript onnxslim       # once, in the aml environment
    python export_onnx.py                                  # everything (about 5-10 minutes)
    python export_onnx.py --skip-yolo                      # only the LSTM
    python export_onnx.py --skip-lstm                      # only YOLO (keeps the LSTM export)
    python export_onnx.py --drive 0                        # skip the driving comparison

Writes results/onnx/:
    lstm_v3.onnx + lstm_v3.json      the LSTM network, and the settings the brain needs with it
                                     (obs, pred, dt, scale, context normalisation, file hashes)
    yolo11n_sim_960_night.onnx       the person detector (dynamic input size: 960 px pictures, 640 px tiles)
    export_report.txt / .json        every check below, with numbers

Checks (the report says PASS / FAIL for each):
  LSTM 1. the ONNX file is a valid model (onnx.checker)
       2. same numbers as PyTorch on REAL inputs - everything the LSTM brain was asked during a
          driving run - and on 1 / 30 / 1000 people at once: largest difference in metres
       3. speed: ms to predict 30 people, PyTorch vs ONNX Runtime
       4. DRIVING: the same dev seeds driven with LSTM_BACKEND = "torch" and = "onnx" -> same
          result, contacts, near misses, closest gap (the deployed model behaves like the evaluated one)
  YOLO 5. day and night validation pictures: the .pt and the .onnx (run with ONNX Runtime only,
          yolo_onnx.py) find the same people - boxes matched by overlap, confidence difference,
          recall against the labels for both, whole picture and sliced
       6. speed: ms per picture
"""
import argparse
import datetime
import glob
import json
import os
import shutil
import time

import numpy as np

import config

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
lines, checks = [], []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def check(name, ok, detail=""):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def versions():
    out = {}
    for mod in ("torch", "onnx", "onnxruntime", "onnxscript", "ultralytics", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "not installed"
    return out


# ===================================================================== LSTM
def record_real_inputs(seed=0, seconds=150.0):
    """everything the LSTM brain is asked during one driving run (dev seed) - real inputs for the comparison"""
    from make_run_dataset import apply_variation, seed_variation
    from planner import Driver
    from simulation import Simulation
    config.use_street_settings()
    old = apply_variation(seed_variation(seed), "town")
    try:
        sim = Simulation(gui=False, layout="town", scenario="crossing", robot=True)
        state = sim.reset(seed=seed)
        drv = Driver(sim, "lstm")
        drv.reset()
        seen = []
        inner = drv.brain.model

        def spy(x, cv):
            seen.append((x.copy(), cv.copy()))
            return inner(x, cv)
        drv.brain.model = spy
        while sim.t < seconds:
            state, info = sim.step(*drv.act(state))
            if info["done"]:
                break
        return seen
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def export_lstm(out_dir, opset):
    import torch
    from lstm_model import OnnxPredictor, TorchPredictor, sha256
    say("\nLSTM")
    tp = TorchPredictor(config.LSTM_MODEL)
    base = os.path.splitext(os.path.basename(config.LSTM_MODEL))[0]
    onnx_path = os.path.join(out_dir, base + ".onnx")
    meta_path = os.path.join(out_dir, base + ".json")
    x = torch.randn(4, tp.obs - 1, tp.n_in)
    cv = torch.randn(4, tp.pred, 2)
    kw = dict(input_names=["x", "cv"], output_names=["offsets"], opset_version=opset)
    t0 = time.time()
    how = "TorchScript exporter"
    try:
        torch.onnx.export(tp.model, (x, cv), onnx_path, dynamo=False,
                          dynamic_axes={"x": {0: "people"}, "cv": {0: "people"}, "offsets": {0: "people"}}, **kw)
    except Exception as e:                                         # newer PyTorch: only the dynamo exporter
        say(f"  (TorchScript exporter not available: {type(e).__name__}: {str(e)[:120]} - using dynamo)")
        how = "dynamo exporter"
        people = torch.export.Dim("people", min=1, max=4096)
        torch.onnx.export(tp.model, (x, cv), onnx_path, dynamo=True,
                          dynamic_shapes={"x": {0: people}, "cv": {0: people}}, **kw)
    say(f"  exported {onnx_path} ({how}, opset {opset}) in {time.time() - t0:.1f} s")
    try:
        import onnx
        onnx.checker.check_model(onnx.load(onnx_path))
        check("LSTM: the ONNX file is a valid model (onnx.checker)", True,
              f"{os.path.getsize(onnx_path) / 1e6:.2f} MB vs .pt {os.path.getsize(config.LSTM_MODEL) / 1e6:.2f} MB")
    except Exception as e:
        check("LSTM: the ONNX file is a valid model (onnx.checker)", False, f"{type(e).__name__}: {e}")
    meta = {"obs": tp.obs, "pred": tp.pred, "dt": tp.dt, "scale": tp.scale, "n_in": tp.n_in, "hidden": tp.hidden,
            "ctx_mean": tp.ctx_mean.tolist(), "ctx_std": tp.ctx_std.tolist(),
            "inputs": {"x": f"(people, {tp.obs - 1}, {tp.n_in}) float32: steps / scale, then the normalised context",
                       "cv": f"(people, {tp.pred}, 2) float32: constant-velocity future offsets (m)"},
            "output": {"offsets": f"(people, {tp.pred}, 2) float32: predicted future offsets from the last position (m), "
                                  f"every {tp.dt} s"},
            "source_pt": config.LSTM_MODEL, "source_pt_sha256": sha256(config.LSTM_MODEL),
            "onnx_sha256": sha256(onnx_path), "opset": opset, "exporter": how,
            "exported_at": datetime.datetime.now().isoformat(timespec="seconds"), "versions": versions()}
    json.dump(meta, open(meta_path, "w"), indent=1)
    op = OnnxPredictor(onnx_path)

    # same numbers: real inputs from a driving run + random batch sizes
    say("  recording what the LSTM brain is asked during one driving run (dev seed 0) ...")
    real = record_real_inputs()
    n_people = sum(len(x) for x, _ in real)
    worst = max(float(np.abs(tp(x, cv) - op(x, cv)).max()) for x, cv in real) if real else float("nan")
    rng = np.random.default_rng(0)
    worst_b = {}
    for n in (1, 30, 1000):
        xb = rng.normal(0, 1, (n, tp.obs - 1, tp.n_in)).astype(np.float32)
        cvb = rng.normal(0, 1, (n, tp.pred, 2)).astype(np.float32)
        worst_b[n] = float(np.abs(tp(xb, cvb) - op(xb, cvb)).max())
    ok = real and worst < 1e-3 and max(worst_b.values()) < 1e-3
    check("LSTM: same predictions as PyTorch", bool(ok),
          f"{len(real)} real calls ({n_people} people-predictions): largest difference {worst * 1000:.4f} mm; "
          f"random batches of 1 / 30 / 1000 people: {', '.join(f'{v * 1000:.4f}' for v in worst_b.values())} mm")
    # speed
    xb = rng.normal(0, 1, (30, tp.obs - 1, tp.n_in)).astype(np.float32)
    cvb = rng.normal(0, 1, (30, tp.pred, 2)).astype(np.float32)
    torch.set_num_threads(1)

    def ms(f):
        for _ in range(20):
            f(xb, cvb)
        t = []
        for _ in range(300):
            t0 = time.perf_counter(); f(xb, cvb); t.append(time.perf_counter() - t0)
        return 1000 * float(np.median(t))
    t_torch, t_onnx = ms(tp), ms(op)
    check("LSTM: speed (30 people, 1 CPU thread)", True,
          f"PyTorch {t_torch:.3f} ms, ONNX Runtime {t_onnx:.3f} ms ({t_torch / t_onnx:.1f}x)")
    return {"onnx": onnx_path, "meta": meta_path, "max_diff_m_real": worst, "max_diff_m_random": worst_b,
            "ms_30_people_torch": t_torch, "ms_30_people_onnx": t_onnx, "real_calls": len(real),
            "real_people_predictions": n_people}


def drive_compare(n_seeds, workers):
    """the same dev seeds with the PyTorch and the ONNX LSTM - the deployed model must drive like the evaluated one"""
    import csv
    from multiprocessing import get_context
    from stress_test import run_stress
    say(f"\nDRIVING: {n_seeds} dev seeds with the LSTM brain, PyTorch vs ONNX ({workers} workers) ...")
    seeds = sorted(int(r["seed"]) for r in csv.DictReader(open("run_data/v3/split.csv")) if r["split"] == "dev")[:n_seeds]
    jobs = [("lstm", s, "clean", "town", "crossing", {"LSTM_BACKEND": b}) for b in ("torch", "onnx") for s in seeds]
    t0 = time.time()
    pool = get_context("spawn").Pool(workers)
    out = pool.map(run_stress, jobs)
    pool.close()
    by = {(j[5]["LSTM_BACKEND"], j[1]): r for j, r in zip(jobs, out)}
    keys = ("result", "ped_collisions", "near_misses", "min_gap", "time", "correct_actions")
    same = [s for s in seeds if all(str(by[("torch", s)][k]) == str(by[("onnx", s)][k]) for k in keys)]
    diff = [s for s in seeds if s not in same]
    detail = f"{len(same)}/{len(seeds)} runs identical ({', '.join(keys)}) in {time.time() - t0:.0f} s"
    if diff:
        detail += "; different: " + "; ".join(
            f"seed {s}: torch {by[('torch', s)]['result']} gap {by[('torch', s)]['min_gap']} / "
            f"onnx {by[('onnx', s)]['result']} gap {by[('onnx', s)]['min_gap']}" for s in diff)
    t_touch = sum(by[("torch", s)]["ped_collisions"] > 0 for s in seeds)
    o_touch = sum(by[("onnx", s)]["ped_collisions"] > 0 for s in seeds)
    detail += f" | runs touching a person: torch {t_touch}, onnx {o_touch}"
    check("DRIVING: the ONNX LSTM drives like the PyTorch LSTM", len(same) >= len(seeds) - 1 and o_touch <= t_touch,
          detail)
    return {"seeds": seeds, "identical": len(same), "different_seeds": diff,
            "runs": [{"backend": j[5]["LSTM_BACKEND"], **r} for j, r in zip(jobs, out)]}


# ===================================================================== YOLO
def _labels(img_path):
    lab = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
    out = []
    if os.path.exists(lab):
        for line in open(lab):
            c, x, y, w, h = map(float, line.split())
            if int(c) == 0:
                out.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return np.array(out).reshape(-1, 4)


def _iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-12)


def _match(a, b, thr=0.5):
    """greedy one-to-one matching by IoU -> list of (i, j, iou)"""
    m = _iou(a, b)
    pairs = []
    while m.size and m.max() >= thr:
        i, j = np.unravel_index(np.argmax(m), m.shape)
        pairs.append((i, j, float(m[i, j])))
        m[i, :] = -1
        m[:, j] = -1
    return pairs


def export_yolo(out_dir, pt, imgsz, opset, n_pics, reexport=False):
    from detect import detect, load_model
    from lstm_model import sha256
    say("\nYOLO")
    onnx_path = os.path.join(out_dir, os.path.basename(os.path.dirname(os.path.dirname(pt))) + ".onnx")
    side = os.path.splitext(onnx_path)[0] + ".json"
    prev = json.load(open(side)) if os.path.exists(side) else {}
    have = os.path.exists(onnx_path)
    if prev:                                                  # we recorded which .pt it came from
        same_source = have and prev.get("source_pt_sha256") == sha256(pt)
    else:                                                     # first export (before this record existed)
        same_source = have and os.path.getmtime(onnx_path) > os.path.getmtime(pt)
    if same_source and not reexport:
        # already exported from this same .pt: only compare (needs ONNX Runtime, not the onnx package)
        say(f"  using the existing export {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB, made "
            f"{datetime.datetime.fromtimestamp(os.path.getmtime(onnx_path)):%Y-%m-%d %H:%M}; --reexport to redo it)")
    else:
        from ultralytics import YOLO
        t0 = time.time()
        made = YOLO(pt).export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True, opset=opset, device="cpu")
        shutil.copy2(made, onnx_path)
        say(f"  exported {onnx_path} in {time.time() - t0:.0f} s ({os.path.getsize(onnx_path) / 1e6:.1f} MB)")
    json.dump({"source_pt": pt, "source_pt_sha256": sha256(pt), "onnx_sha256": sha256(onnx_path), "imgsz": imgsz,
               "dynamic": True, "classes": ["person"], "letterbox": "rect (pad to a multiple of 32), grey 114",
               "nms_iou": 0.7, "output": "(1, 5, N): cx, cy, w, h (letterboxed pixels), person score"},
              open(side, "w"), indent=1)
    m_pt, m_onnx = load_model(pt), load_model(onnx_path)
    pics = []
    for folder, kind in (("dataset", "day"), ("dataset_night", "night")):
        found = sorted(glob.glob(os.path.join(folder, "images", "val", "*.jpg")))[:n_pics]
        pics += [(p, kind) for p in found]
    if not pics:
        check("YOLO: same detections as the .pt", False, "no validation pictures found in dataset*/images/val")
        return {"onnx": onnx_path}
    res = {}
    for sliced in (False, True):
        use = pics if not sliced else pics[::5]
        stats = {"pt_boxes": 0, "onnx_boxes": 0, "matched": 0, "ious": [], "conf_diff": [],
                 "labels": 0, "found_pt": 0, "found_onnx": 0, "ms_pt": [], "ms_onnx": []}
        for path, kind in use:
            gt = _labels(path)
            t0 = time.perf_counter(); b1, c1 = detect(m_pt, path, imgsz=imgsz, slice=sliced); t1 = time.perf_counter()
            b2, c2 = detect(m_onnx, path, imgsz=imgsz, slice=sliced); t2 = time.perf_counter()
            stats["ms_pt"].append(1000 * (t1 - t0)); stats["ms_onnx"].append(1000 * (t2 - t1))
            pairs = _match(b1, b2)
            stats["pt_boxes"] += len(b1); stats["onnx_boxes"] += len(b2); stats["matched"] += len(pairs)
            stats["ious"] += [p[2] for p in pairs]
            stats["conf_diff"] += [abs(float(c1[i]) - float(c2[j])) for i, j, _ in pairs]
            stats["labels"] += len(gt)
            stats["found_pt"] += len(_match(gt, b1)); stats["found_onnx"] += len(_match(gt, b2))
        label = "sliced" if sliced else "whole picture"
        agree = stats["matched"] / max(1, max(stats["pt_boxes"], stats["onnx_boxes"]))
        rec_pt = stats["found_pt"] / max(1, stats["labels"]); rec_onnx = stats["found_onnx"] / max(1, stats["labels"])
        ok = agree >= 0.97 and abs(rec_pt - rec_onnx) <= 0.02
        check(f"YOLO: same detections as the .pt ({label}, {len(use)} day + night pictures)", ok,
              f"boxes .pt {stats['pt_boxes']} / .onnx {stats['onnx_boxes']}, matched {stats['matched']} "
              f"({100 * agree:.1f} %), mean IoU {np.mean(stats['ious']) if stats['ious'] else float('nan'):.3f}, "
              f"largest confidence difference {max(stats['conf_diff']) if stats['conf_diff'] else 0:.3f}; "
              f"recall vs labels .pt {100 * rec_pt:.1f} % / .onnx {100 * rec_onnx:.1f} %")
        check(f"YOLO: speed ({label})", True,
              f".pt (ultralytics, {'mps' if 'mps' in str(getattr(m_pt, 'device', '')) else 'its device'}) "
              f"{np.median(stats['ms_pt']):.0f} ms, .onnx (ONNX Runtime, CPU, no PyTorch) "
              f"{np.median(stats['ms_onnx']):.0f} ms per picture")
        res[label] = {k: (v if not isinstance(v, list) else (float(np.mean(v)) if v else None)) for k, v in stats.items()}
        res[label].update(agreement=agree, recall_pt=rec_pt, recall_onnx=rec_onnx)
    return {"onnx": onnx_path, "source_pt": pt, **res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--yolo", default=config.YOLO_MODEL)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--pictures", type=int, default=25, help="validation pictures per lighting (day, night)")
    ap.add_argument("--skip-yolo", action="store_true")
    ap.add_argument("--skip-lstm", action="store_true", help="keep the LSTM export already in --out (implies --drive 0)")
    ap.add_argument("--reexport", action="store_true", help="export YOLO again even if this .pt was exported before")
    ap.add_argument("--drive", type=int, default=20, help="dev seeds to drive with both backends (0 = skip)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    say(f"ONNX EXPORT - {datetime.datetime.now():%Y-%m-%d %H:%M} - {HERE}")
    say("versions: " + ", ".join(f"{k} {v}" for k, v in versions().items()))
    rep = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "versions": versions()}
    if not a.skip_lstm:
        rep["lstm"] = export_lstm(a.out, a.opset)
    if a.drive and not a.skip_lstm:
        rep["driving"] = drive_compare(a.drive, a.workers)
    if not a.skip_yolo:
        rep["yolo"] = export_yolo(a.out, a.yolo, a.imgsz, a.opset, a.pictures, a.reexport)
    if a.skip_lstm:                                        # keep the earlier LSTM / driving results in the totals
        try:
            prev = json.load(open(os.path.join(a.out, "export_report.json")))
            kept = [c for c in prev.get("checks", []) if c["check"].startswith(("LSTM", "DRIVING"))]
            checks[:0] = kept
            for k in ("lstm", "driving"):
                if k in prev:
                    rep[k] = prev[k]
        except Exception:
            pass
    n_fail = sum(c["status"] == "FAIL" for c in checks)
    say(f"\n{len(checks) - n_fail} PASS | {n_fail} FAIL")
    say("The ONNX models give the same answers - ready for the API." if not n_fail else
        "Something differs - see the FAIL lines above.")
    rep["checks"] = checks
    if a.skip_lstm and os.path.exists(os.path.join(a.out, "export_report.txt")):
        prev = open(os.path.join(a.out, "export_report.txt")).read().split("\nYOLO")[0]
        lines[:] = [prev, "", "(YOLO re-run " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M") + ")"] + \
            [l for l in lines if not l.startswith(("ONNX EXPORT", "versions:"))]
    open(os.path.join(a.out, "export_report.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(rep, open(os.path.join(a.out, "export_report.json"), "w"), indent=1, default=str)
    print(f"Saved {a.out}/ (ONNX files, export_report.txt, export_report.json)")


if __name__ == "__main__":
    main()
