"""service/predictor.py - the models behind the SEE YOU COMING web service (no PyTorch, no simulator).

Two parts, both on ONNX Runtime only:

  TrajectoryPredictor  - where will each person be in the next 3.2 s?
      brain "lstm":       LSTM v3 (results/onnx/lstm_v3.onnx), exactly the network the car uses
      brain "cv":         constant velocity (the baseline)
      motion_gate=True:   (Anirudh's idea) a person who moved no more than 0.25 m in the last 0.5 s
                          is predicted to stay put - the LSTM otherwise predicts a slow drift for
                          people standing still (dev runs: median 0.7 m in 3.2 s)
      wobble flag:        (Anirudh's idea) the person stopped and started, or turned back, in the
                          last 2 s and is not yet moving steadily - the car would wait for them

  PersonDetector       - YOLO11n trained on the simulator's camera (results/onnx/yolo11n_sim_960_night.onnx)

Context: in the car, the LSTM also gets 33 context numbers per moment (kerb, crossing and its light,
nearest car, the robot car, the 3 nearest people - lstm_features.py). A client of this service can send
them ("context": 7 rows x 33 numbers, raw, in lstm_features.NAMES order); without them the service uses
the training average (normalised 0), which is weaker - the answer says which was used.

The history of a person is a list of [t, x, y] (seconds, metres, any fixed ground frame), oldest first.
The LSTM needs 2.8 s of it; with less, the answer is constant velocity ("source": "cv_fallback").
"""
import hashlib
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

GATE_DIST, GATE_WINDOW = 0.25, 0.5           # m, s (config.MOTION_GATE_DIST / _WINDOW)
VEL_WINDOW, VEL_STILL = 0.6, 0.15            # s, m/s (config.VELOCITY_WINDOW / VELOCITY_STILL)
WOB_WINDOW, WOB_FAST, WOB_SLOW, WOB_STEADY = 2.0, 0.6, 0.2, 1.0   # (config.WOBBLE_*)

# ---- guardrails -------------------------------------------------------------------------------------------
# Hard limits: the request is refused (HTTP 422) with a message saying what is wrong.
MAX_COORD = 10_000.0          # m: a position farther than 10 km from the origin is not a street scene
MAX_SPAN, MAX_GAP = 30.0, 5.0  # s: history longer than 30 s, or a gap over 5 s = a stale or broken track
MAX_PIXELS = 4096             # px: largest picture side for /detect
# Soft limits: the request is answered, but with constant velocity instead of the LSTM, and a warning.
PED_MAX_SPEED = 3.0           # m/s over the last second: faster than a running pedestrian (training: about 0-2.5 m/s)
JUMP_M, JUMP_DT = 2.0, 0.5    # m within 0.5 s: the track jumped (often two people swapped)
# Output checks on the LSTM's own answer: rejected -> constant velocity, with a warning.
OUT_MAX_SPEED = 4.0           # m/s between two predicted points
OUT_MAX_DEV = 6.0             # m from the constant-velocity point at 3.2 s


class PictureTooLarge(ValueError):
    pass


def hard_checks(h):
    """Raise ValueError (-> HTTP 422) for inputs no model should answer."""
    if np.abs(h[:, 1:]).max() > MAX_COORD:
        raise ValueError(f"position more than {MAX_COORD / 1000:.0f} km from the origin - send metres in a local frame")
    if h[-1, 0] - h[0, 0] > MAX_SPAN:
        raise ValueError(f"history spans {h[-1, 0] - h[0, 0]:.1f} s; send at most the last {MAX_SPAN:.0f} s")
    gaps = np.diff(h[:, 0])
    if gaps.max() > MAX_GAP:
        raise ValueError(f"gap of {gaps.max():.1f} s inside the history (max {MAX_GAP:.0f} s): the track is stale or broken")


def soft_checks(h):
    """Warnings for inputs outside what the LSTM was trained on (answered with constant velocity)."""
    warn = []
    t_end = h[-1, 0]
    old = h[h[:, 0] <= t_end - 1.0 + 1e-9]
    ref = old[-1] if len(old) else h[0]
    dt = max(t_end - ref[0], 1e-6)
    speed = math.hypot(h[-1, 1] - ref[1], h[-1, 2] - ref[2]) / dt
    if speed > PED_MAX_SPEED:
        warn.append(f"moving at {speed:.1f} m/s over the last second, faster than a running pedestrian "
                    f"(the LSTM was trained on 0-2.5 m/s): constant velocity used")
    steps = np.hypot(np.diff(h[:, 1]), np.diff(h[:, 2]))
    dts = np.diff(h[:, 0])
    jumps = steps[(dts <= JUMP_DT) & (steps > JUMP_M)]
    if len(jumps):
        warn.append(f"the track jumps {jumps.max():.1f} m between two samples (a tracking error?): constant velocity used")
    return warn


def output_problem(xy, cv_xy, dt):
    """Why an LSTM prediction cannot be trusted, or None."""
    xy = np.asarray(xy, dtype=float)
    if not np.all(np.isfinite(xy)):
        return "the LSTM returned a non-finite value"
    v = np.hypot(*np.diff(xy, axis=0).T) / dt
    if v.max() > OUT_MAX_SPEED:
        return f"the LSTM predicted {v.max():.1f} m/s (max {OUT_MAX_SPEED:.0f})"
    dev = float(np.hypot(*(xy[-1] - np.asarray(cv_xy)[-1])))
    if dev > OUT_MAX_DEV:
        return f"the LSTM's 3.2 s point is {dev:.1f} m from constant velocity (max {OUT_MAX_DEV:.0f})"
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_history(history):
    h = np.asarray(history, dtype=float)
    if h.ndim != 2 or h.shape[1] != 3 or len(h) < 2:
        raise ValueError("history must be a list of at least 2 [t, x, y] points")
    if not np.all(np.isfinite(h)):
        raise ValueError("history contains NaN or infinite values")
    h = h[np.argsort(h[:, 0], kind="stable")]
    if np.any(np.diff(h[:, 0]) <= 0):
        raise ValueError("history times must be strictly increasing")
    return h


def velocity(h):
    """Straight-line fit over the last VEL_WINDOW s (as brains.estimate_velocity); (0, 0) if standing."""
    pts = h[h[:, 0] >= h[-1, 0] - VEL_WINDOW - 1e-9]
    if len(pts) < 2:
        pts = h[-2:]
    t = pts[:, 0] - pts[:, 0].mean()
    den = float((t * t).sum())
    if den < 1e-12:
        return 0.0, 0.0
    vx = float((t * (pts[:, 1] - pts[:, 1].mean())).sum() / den)
    vy = float((t * (pts[:, 2] - pts[:, 2].mean())).sum() / den)
    return (0.0, 0.0) if math.hypot(vx, vy) < VEL_STILL else (vx, vy)


def gated_still(h):
    """True if the person moved no more than GATE_DIST m in the last GATE_WINDOW s.
    None if the history is shorter than the window (no decision)."""
    t_end = h[-1, 0]
    if h[0, 0] > t_end - GATE_WINDOW + 1e-6:
        return None
    old = h[h[:, 0] <= t_end - GATE_WINDOW + 1e-6][-1]
    return math.hypot(h[-1, 1] - old[1], h[-1, 2] - old[2]) <= GATE_DIST


def wobbling(h):
    """True if in the last WOB_WINDOW s the person both walked and stood, or turned back, and over the
    last WOB_STEADY s has neither walked steadily the same way nor stood still (planner._wobble_motion)."""
    span = min(WOB_WINDOW + 0.5, h[-1, 0] - h[0, 0])
    if span < WOB_STEADY + 0.5:
        return False
    ts = h[-1, 0] - np.arange(0.0, span + 1e-9, 0.25)[::-1]
    px, py = np.interp(ts, h[:, 0], h[:, 1]), np.interp(ts, h[:, 0], h[:, 2])
    vel = np.stack([px[2:] - px[:-2], py[2:] - py[:-2]], axis=1) / 0.5
    tv, sp = ts[2:], np.hypot(vel[:, 0], vel[:, 1])

    def turned(v, s, lim):
        fast = s > 0.4
        if fast.sum() < 2:
            return False
        a, n = v[fast], s[fast]
        return bool((a @ a.T < lim * n[:, None] * n[None, :]).any())

    win = tv >= h[-1, 0] - WOB_WINDOW - 1e-6
    wob = (sp[win].max() > WOB_FAST and sp[win].min() < WOB_SLOW) or turned(vel[win], sp[win], -0.3)
    last = tv >= h[-1, 0] - WOB_STEADY - 1e-6
    steady = (bool((sp[last] > 0.4).all()) and not turned(vel[last], sp[last], 0.7)) or \
        bool((sp[last] < WOB_SLOW).all())
    return bool(wob and not steady)


class TrajectoryPredictor:
    def __init__(self, onnx_path=None, meta_path=None, threads=1):
        import onnxruntime as ort
        self.onnx_path = onnx_path or os.environ.get("LSTM_ONNX", os.path.join(ROOT, "results/onnx/lstm_v3.onnx"))
        meta_path = meta_path or os.path.splitext(self.onnx_path)[0] + ".json"
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.obs, self.pred, self.dt = int(self.meta["obs"]), int(self.meta["pred"]), float(self.meta["dt"])
        self.scale = float(self.meta["scale"])
        self.ctx_mean = np.asarray(self.meta["ctx_mean"], dtype=np.float32)
        self.ctx_std = np.asarray(self.meta["ctx_std"], dtype=np.float32)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(self.onnx_path, so, providers=["CPUExecutionProvider"])
        self.sha256 = sha256(self.onnx_path)
        self.times = (np.arange(self.pred + 1) * self.dt).round(3).tolist()
        self.span = (self.obs - 1) * self.dt          # 2.8 s of history needed

    def info(self):
        return {"model": os.path.basename(self.onnx_path), "sha256": self.sha256,
                "history_needed_s": round(self.span, 2), "horizon_s": round(self.pred * self.dt, 2),
                "step_s": self.dt, "context_features": len(self.ctx_mean),
                "brains": ["lstm", "cv"], "trained_from": self.meta.get("source_pt")}

    def _cv(self, h):
        vx, vy = velocity(h)
        t = np.asarray(self.times)
        return np.stack([h[-1, 1] + vx * t, h[-1, 2] + vy * t], axis=1)

    def predict(self, people, brain="lstm", motion_gate=True):
        """people: list of {"id", "history": [[t, x, y], ...], "context": optional 7 x 33}.
        Returns (results, n_model_calls, model_seconds)."""
        if brain not in ("lstm", "cv"):
            raise ValueError("brain must be 'lstm' or 'cv'")
        out, ready = [], []
        for p in people:
            h = _clean_history(p["history"])
            hard_checks(h)
            warn = soft_checks(h)
            res = {"id": p.get("id"), "times": self.times, "wobbling": wobbling(h), "warnings": list(warn)}
            still = gated_still(h) if motion_gate else None
            if still:
                res.update(xy=np.repeat(h[-1:, 1:], len(self.times), axis=0), source="motion_gate", context="-")
            elif brain == "cv":
                res.update(xy=self._cv(h), source="cv", context="-")
            elif warn:                                   # outside the LSTM's training range
                res.update(xy=self._cv(h), source="cv_guardrail", context="-")
            elif h[-1, 0] - h[0, 0] < self.span - 1e-6:
                res.update(xy=self._cv(h), source="cv_fallback", context="-")
            else:
                ready.append((len(out), h, p.get("context")))
            out.append(res)
        model_s, calls = 0.0, 0
        if ready:
            X, CV = [], []
            for _, h, ctx in ready:
                tk = h[-1, 0] - (self.obs - 1 - np.arange(self.obs)) * self.dt
                pts = np.stack([np.interp(tk, h[:, 0], h[:, 1]), np.interp(tk, h[:, 0], h[:, 2])], axis=1)
                steps = np.diff(pts, axis=0)
                if ctx is None:
                    c = np.zeros((self.obs - 1, len(self.ctx_mean)), dtype=np.float32)
                else:
                    c = np.asarray(ctx, dtype=np.float32)
                    if c.shape != (self.obs - 1, len(self.ctx_mean)) or not np.all(np.isfinite(c)):
                        raise ValueError(f"context must be {self.obs - 1} rows x {len(self.ctx_mean)} finite numbers")
                    c = (c - self.ctx_mean) / self.ctx_std
                X.append(np.concatenate([steps / self.scale, c], axis=1))
                CV.append(steps[-1][None, :] * np.arange(1, self.pred + 1)[:, None])
            import time
            t0 = time.perf_counter()
            off = self.session.run(None, {"x": np.stack(X).astype(np.float32),
                                          "cv": np.stack(CV).astype(np.float32)})[0]
            model_s, calls = time.perf_counter() - t0, 1
            for (i, h, ctx), o in zip(ready, off):
                p0 = h[-1, 1:]
                xy = np.vstack([p0[None], p0[None] + o])
                cv_xy = self._cv(h)
                problem = output_problem(xy, cv_xy, self.dt)
                if problem:                              # never pass on a broken prediction
                    out[i].update(xy=cv_xy, source="cv_guardrail", context="-")
                    out[i]["warnings"].append(problem + ": constant velocity used")
                else:
                    out[i].update(xy=xy, source="lstm", context="given" if ctx is not None else "training average")
        for r in out:
            r["xy"] = np.round(np.asarray(r["xy"], dtype=float), 3).tolist()
        return out, calls, model_s


class PersonDetector:
    def __init__(self, onnx_path=None, threads=0):
        import sys
        sys.path.insert(0, ROOT)
        from yolo_onnx import OnnxYolo
        self.onnx_path = onnx_path or os.environ.get(
            "YOLO_ONNX", os.path.join(ROOT, "results/onnx/yolo11n_sim_960_night.onnx"))
        self.model = OnnxYolo(self.onnx_path, threads=threads)
        self.sha256 = sha256(self.onnx_path)

    def info(self):
        return {"model": os.path.basename(self.onnx_path), "sha256": self.sha256, "imgsz": 960}

    def detect(self, image_bytes, conf=0.3, imgsz=960):
        import cv2
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not read the picture (send a JPEG or PNG)")
        if max(img.shape[:2]) > MAX_PIXELS:
            raise PictureTooLarge(f"picture is {img.shape[1]} x {img.shape[0]} px; the largest side may be {MAX_PIXELS} px")
        r = self.model.predict(img, conf=conf, imgsz=imgsz)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes.xyxy, "cpu") else np.asarray(r.boxes.xyxy)
        confs = r.boxes.conf.cpu().numpy() if hasattr(r.boxes.conf, "cpu") else np.asarray(r.boxes.conf)
        h, w = img.shape[:2]
        return {"width": int(w), "height": int(h),
                "people": [{"box": [round(float(v), 1) for v in b], "confidence": round(float(c), 3),
                            "feet_px": [round(float((b[0] + b[2]) / 2), 1), round(float(b[3]), 1)]}
                           for b, c in zip(boxes, confs)]}
