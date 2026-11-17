"""lstm_model.py - the trained LSTM predictor, run with PyTorch or with ONNX Runtime.

    from lstm_model import load_predictor
    p = load_predictor()                    # config.LSTM_BACKEND: "torch" (the .pt) or "onnx" (the .onnx)
    offsets = p(x, cv)                      # x (n, obs-1, n_in) float32, cv (n, pred, 2) -> (n, pred, 2)
    p.obs, p.pred, p.dt, p.ctx_mean, ...    # the settings the model was trained with

Both backends compute exactly the same network (the one in train_lstm.py, residual=True):
an LSTM over the person's last 2.8 s of steps + context, a small head, and the 3.2 s future
as a correction added to constant velocity. ONNX Runtime needs no PyTorch - that is what the
API / Docker image / Hugging Face demo use (export_onnx.py makes the .onnx and checks that it
gives the same answers as the .pt).

The .onnx file holds only the network. Everything else the brain needs (obs, pred, dt, scale,
the context normalisation) is in a small .json next to it, written by export_onnx.py.
"""
import hashlib
import json
import os

import numpy as np

import config

META_KEYS = ("obs", "pred", "dt", "scale", "n_in", "hidden")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def torch_network(n_in, hidden, pred, scale):
    """The PyTorch module (same layers and names as train_lstm.Predictor, residual=True)."""
    import torch
    import torch.nn as nn

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, pred * 2))

        def forward(self, x, cv):
            _, (h, _) = self.lstm(x)
            return cv + torch.cumsum(self.head(h[-1]).view(-1, pred, 2), dim=1) * scale

    return Predictor()


class _Base:
    def _set_meta(self, meta):
        self.obs, self.pred = int(meta["obs"]), int(meta["pred"])
        self.dt, self.scale = float(meta["dt"]), float(meta["scale"])
        self.n_in, self.hidden = int(meta["n_in"]), int(meta["hidden"])
        self.ctx_mean = np.asarray(meta["ctx_mean"], dtype=np.float32)
        self.ctx_std = np.asarray(meta["ctx_std"], dtype=np.float32)


class TorchPredictor(_Base):
    backend = "torch"

    def __init__(self, path=None):
        import torch
        self.torch = torch
        self.path = path or config.LSTM_MODEL
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        self.checkpoint = ck
        self._set_meta(ck)
        self.model = torch_network(self.n_in, self.hidden, self.pred, self.scale)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    def __call__(self, x, cv):
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(np.ascontiguousarray(x, np.float32)),
                              self.torch.from_numpy(np.ascontiguousarray(cv, np.float32))).numpy()


class OnnxPredictor(_Base):
    backend = "onnx"

    def __init__(self, path=None, threads=None):
        import onnxruntime as ort
        self.path = path or config.LSTM_ONNX
        meta_path = os.path.splitext(self.path)[0] + ".json"
        if not os.path.exists(self.path) or not os.path.exists(meta_path):
            raise FileNotFoundError(f"{self.path} / {meta_path} missing - run python export_onnx.py first")
        meta = json.load(open(meta_path))
        if meta.get("onnx_sha256") and meta["onnx_sha256"] != sha256(self.path):
            raise ValueError(f"{self.path} does not match {meta_path} (re-run export_onnx.py)")
        self.meta = meta
        self._set_meta(meta)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads or config.LSTM_ONNX_THREADS)
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
        names = [i.name for i in self.session.get_inputs()]
        self.in_x, self.in_cv = ("x", "cv") if {"x", "cv"} <= set(names) else (names[0], names[1])
        self.out = self.session.get_outputs()[0].name

    def __call__(self, x, cv):
        return self.session.run([self.out], {self.in_x: np.ascontiguousarray(x, np.float32),
                                             self.in_cv: np.ascontiguousarray(cv, np.float32)})[0]


def load_predictor(backend=None, path=None):
    backend = backend or config.LSTM_BACKEND
    if backend == "torch":
        return TorchPredictor(path)
    if backend == "onnx":
        return OnnxPredictor(path)
    raise ValueError(f"LSTM_BACKEND must be 'torch' or 'onnx', not {backend!r}")
