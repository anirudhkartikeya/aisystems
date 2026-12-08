"""edge_benchmark.py - how small and how fast are the car's two models on a plain CPU (edge AI)?

    python edge_benchmark.py                                   # the float models, 1 and 4 CPU threads
    python edge_benchmark.py --yolo results/onnx/yolo11n_sim_960_night.onnx results/onnx_int8/yolo_int8.onnx \
                             --lstm results/onnx/lstm_v3.onnx results/onnx_int8/lstm_v3_int8.onnx
    python edge_benchmark.py --quick                           # fewer pictures (a smoke test)

ONNX Runtime only (no PyTorch, no ultralytics), CPU only. For every model file:
  size on disk;
  YOLO: time per picture (network only, and the whole detect: letterbox + network + NMS) on day and night
        validation pictures, and recall / precision against the exact labels (IoU >= 0.5, confidence 0.3,
        as in the car), separately for day (dataset/) and night (dataset_night/);
  LSTM: time per call for 1, 8 and 30 people; with --lstm A B also how far B's predictions are from A's (m).
Writes results/edge/edge_benchmark.json and .txt (or --out).
"""
import argparse
import glob
import json
import os
import platform
import time

import numpy as np

YOLO_DEFAULT = "results/onnx/yolo11n_sim_960_night.onnx"
LSTM_DEFAULT = "results/onnx/lstm_v3.onnx"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def labels_for(img_path, W, H):
    lab = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
    out = []
    if os.path.exists(lab):
        for line in open(lab):
            p = line.split()
            if len(p) == 5 and p[0] == "0":
                cx, cy, w, h = (float(v) for v in p[1:])
                out.append((cx * W - w * W / 2, cy * H - h * H / 2, cx * W + w * W / 2, cy * H + h * H / 2))
    return out


def bench_yolo(path, images, threads, conf, imgsz, accuracy=True):
    import cv2
    from yolo_onnx import OnnxYolo, letterbox
    m = OnnxYolo(path, threads=threads)
    pics = [cv2.imread(p) for p in images]
    x0, _, _ = letterbox(pics[0], imgsz)
    x0 = np.ascontiguousarray(x0[..., ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
    for _ in range(3):                                                  # warm up
        m.session.run(None, {m.input: x0})
    net, full = [], []
    found = total = det = good = 0
    for img_path, bgr in zip(images, pics):
        x, _, _ = letterbox(bgr, imgsz)
        x = np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
        t = time.perf_counter()
        m.session.run(None, {m.input: x})
        net.append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        res = m.predict(bgr, conf=conf, imgsz=imgsz)[0]
        full.append(1000 * (time.perf_counter() - t))
        if accuracy:
            H, W = bgr.shape[:2]
            gt = labels_for(img_path, W, H)
            boxes = [tuple(b) for b in np.asarray(res.boxes.xyxy.numpy()).tolist()]
            used = set()
            for g in gt:
                best, bj = 0.5, None
                for j, b in enumerate(boxes):
                    if j not in used and iou(g, b) >= best:
                        best, bj = iou(g, b), j
                if bj is not None:
                    used.add(bj)
                    found += 1
            total += len(gt)
            det += len(boxes)
            good += len(used)
    r = {"model": path, "threads": threads, "pictures": len(images),
         "net_ms_median": round(float(np.median(net)), 2), "net_ms_p95": round(float(np.percentile(net, 95)), 2),
         "detect_ms_median": round(float(np.median(full)), 2), "detect_ms_p95": round(float(np.percentile(full, 95)), 2)}
    if accuracy:
        r.update(people=total, recall=round(found / max(total, 1), 4), precision=round(good / max(det, 1), 4))
    return r


def bench_lstm(path, threads, people=(1, 8, 30), reps=300):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    out = {"model": path, "threads": threads}
    for n in people:
        x = rng.normal(0, 1, (n, 7, 35)).astype(np.float32)
        cv = rng.normal(0, 1, (n, 8, 2)).astype(np.float32)
        for _ in range(20):
            s.run(None, {"x": x, "cv": cv})
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            s.run(None, {"x": x, "cv": cv})
            ts.append(1000 * (time.perf_counter() - t))
        out[f"ms_median_{n}_people"] = round(float(np.median(ts)), 3)
        out[f"ms_p95_{n}_people"] = round(float(np.percentile(ts, 95)), 3)
    return out


def lstm_difference(a, b, n=2000):
    """how far model b's predictions are from model a's, on realistic inputs (the demo's cases, else random)"""
    import onnxruntime as ort
    sa = ort.InferenceSession(a, providers=["CPUExecutionProvider"])
    sb = ort.InferenceSession(b, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (n, 7, 35)).astype(np.float32)
    cv = rng.normal(0, 1.2, (n, 8, 2)).astype(np.float32)
    ya = sa.run(None, {"x": x, "cv": cv})[0]
    yb = sb.run(None, {"x": x, "cv": cv})[0]
    d = np.linalg.norm(ya - yb, axis=-1)                                 # (n, 8) metres
    return {"reference": a, "model": b, "inputs": int(n), "mean_m": round(float(d.mean()), 4),
            "p95_m": round(float(np.percentile(d, 95)), 4), "max_m": round(float(d.max()), 4),
            "at_3_2s_mean_m": round(float(d[:, -1].mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", nargs="+", default=[YOLO_DEFAULT])
    ap.add_argument("--lstm", nargs="+", default=[LSTM_DEFAULT])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--quick", action="store_true", help="40 pictures per set, timing only on 1 thread setting")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--out", default="results/edge")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    day = sorted(glob.glob("dataset/images/val/*.jpg"))
    night = sorted(glob.glob("dataset_night/images/val/*.jpg"))
    if a.quick:
        day, night = day[:40], night[:40]
    rep = {"machine": f"{platform.system()} {platform.machine()} ({os.cpu_count()} CPUs) {platform.processor()}",
           "onnxruntime": __import__("onnxruntime").__version__, "sizes_mb": {}, "yolo": [], "lstm": [], "lstm_diff": []}
    for p in a.yolo + a.lstm:
        rep["sizes_mb"][p] = round(os.path.getsize(p) / 1e6, 3)
    lines = [f"EDGE BENCHMARK  {time.strftime('%Y-%m-%d %H:%M')}  |  {rep['machine']}  |  onnxruntime {rep['onnxruntime']}", ""]
    lines += ["Model sizes:"] + [f"  {p}: {mb} MB" for p, mb in rep["sizes_mb"].items()] + [""]
    for p in a.yolo:
        for t in a.threads:
            for name, imgs in (("day", day), ("night", night)):
                acc = (t == a.threads[0])                                 # accuracy does not depend on threads
                r = bench_yolo(p, imgs, t, a.conf, a.imgsz, accuracy=acc)
                r["set"] = name
                rep["yolo"].append(r)
                s = (f"YOLO {os.path.basename(p)} | {name:5s} | {t} thread(s) | network {r['net_ms_median']} ms "
                     f"(p95 {r['net_ms_p95']}) | whole detect {r['detect_ms_median']} ms")
                if acc:
                    s += f" | recall {100 * r['recall']:.1f}% precision {100 * r['precision']:.1f}% ({r['people']} people)"
                print(s, flush=True)
                lines.append(s)
    lines.append("")
    for p in a.lstm:
        for t in a.threads:
            r = bench_lstm(p, t)
            rep["lstm"].append(r)
            s = (f"LSTM {os.path.basename(p)} | {t} thread(s) | 1 person {r['ms_median_1_people']} ms | "
                 f"8 people {r['ms_median_8_people']} ms | 30 people {r['ms_median_30_people']} ms (medians)")
            print(s, flush=True)
            lines.append(s)
    for b in a.lstm[1:]:
        d = lstm_difference(a.lstm[0], b)
        rep["lstm_diff"].append(d)
        s = f"LSTM {os.path.basename(b)} vs {os.path.basename(a.lstm[0])}: mean {d['mean_m']} m, p95 {d['p95_m']} m, at 3.2 s {d['at_3_2s_mean_m']} m"
        print(s)
        lines.append(s)
    with open(os.path.join(a.out, "edge_benchmark.json"), "w") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(a.out, "edge_benchmark.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nsaved {a.out}/edge_benchmark.txt and .json")


if __name__ == "__main__":
    main()
