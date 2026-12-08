"""quantize_models.py - INT8 versions of the car's two models, for small edge devices.

    pip install onnx                       # once (ONNX Runtime's quantizer needs it)
    python quantize_models.py              # makes results/onnx_int8/, then compares float vs INT8
    python quantize_models.py --no-bench   # only make the files

LSTM: dynamic quantization (weights stored as 8-bit integers, activations quantized on the fly).
YOLO: static quantization (QDQ, per-channel weights), calibrated on 120 validation pictures
      (60 day, 60 night). The detection head's post-processing (box decoding, not the convolutions)
      stays in float - it is tiny and quantizing it costs accuracy (--quantize-head to include it).
Then edge_benchmark.py compares size, speed and accuracy of the float and INT8 files.
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np

SRC_YOLO = "results/onnx/yolo11n_sim_960_night.onnx"
SRC_LSTM = "results/onnx/lstm_v3.onnx"
OUT = "results/onnx_int8"


class Pictures:
    """calibration data reader: letterboxed validation pictures, exactly as the car feeds YOLO"""

    def __init__(self, input_name, paths, imgsz):
        import cv2
        from yolo_onnx import letterbox
        self.items = []
        for p in paths:
            img, _, _ = letterbox(cv2.imread(p), imgsz)
            x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
            self.items.append({input_name: x})
        self.i = 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        self.i += 1
        return self.items[self.i - 1]

    def rewind(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=int, default=60, help="calibration pictures per set (day, night)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--quantize-head", action="store_true")
    ap.add_argument("--no-bench", action="store_true")
    a = ap.parse_args()
    try:
        import onnx
    except ImportError:
        sys.exit("needs the onnx package:  pip install onnx")
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    os.makedirs(OUT, exist_ok=True)

    lstm_out = os.path.join(OUT, "lstm_v3_int8.onnx")
    quantize_dynamic(SRC_LSTM, lstm_out, weight_type=QuantType.QInt8)
    import shutil                                            # the service reads the model's settings from <name>.json
    shutil.copyfile(os.path.splitext(SRC_LSTM)[0] + ".json", os.path.splitext(lstm_out)[0] + ".json")
    print(f"LSTM -> {lstm_out}: {os.path.getsize(SRC_LSTM) / 1e3:.0f} KB -> {os.path.getsize(lstm_out) / 1e3:.0f} KB")

    src = SRC_YOLO
    pre = os.path.join(OUT, "yolo_pre.onnx")
    try:                                                     # shape inference + graph clean-up, recommended
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(SRC_YOLO, pre, skip_symbolic_shape=False)
        src = pre
    except Exception as e:                                   # dynamic shapes can defeat it: quantize as is
        print(f"(pre-processing skipped: {e})")
    model = onnx.load(src)
    exclude = []
    if not a.quantize_head:
        exclude = [n.name for n in model.graph.node if "/model.23/" in n.name and n.op_type != "Conv"]
    day = sorted(glob.glob("dataset/images/train/*.jpg"))
    night = sorted(glob.glob("dataset_night/images/train/*.jpg"))
    rng = np.random.default_rng(0)
    pics = list(rng.choice(day, min(a.calib, len(day)), replace=False)) + \
        list(rng.choice(night, min(a.calib, len(night)), replace=False))
    name = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    yolo_out = os.path.join(OUT, "yolo_int8.onnx")
    print(f"YOLO: calibrating on {len(pics)} training pictures (day + night), {len(exclude)} head nodes kept in float ...")
    quantize_static(src, yolo_out, Pictures(name, pics, a.imgsz), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=exclude)
    if os.path.exists(pre):
        os.remove(pre)
    print(f"YOLO -> {yolo_out}: {os.path.getsize(SRC_YOLO) / 1e6:.1f} MB -> {os.path.getsize(yolo_out) / 1e6:.1f} MB")

    if not a.no_bench:
        subprocess.run([sys.executable, "edge_benchmark.py", "--yolo", SRC_YOLO, yolo_out,
                        "--lstm", SRC_LSTM, lstm_out], check=False)


if __name__ == "__main__":
    main()
