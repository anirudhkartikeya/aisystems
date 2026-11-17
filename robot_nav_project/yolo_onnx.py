"""yolo_onnx.py - run the exported YOLO person detector with ONNX Runtime only (no PyTorch, no ultralytics).

    from detect import load_model, detect
    model = load_model("results/onnx/yolo11n_sim_960_night.onnx")   # -> OnnxYolo (this file)
    boxes, conf = detect(model, "picture.jpg")                       # same call as with the .pt

It does what ultralytics does around the network, so the answers match the .pt model:
  1. letterbox: scale the picture to fit imgsz (keeping its shape), pad with grey (114) only up to
     the next multiple of 32 (ultralytics' "rect" mode: 640 x 480 -> 960 x 736)
  2. RGB, 0..1, channels first -> the network -> (1, 4 + classes, N) candidate boxes (centre x/y,
     width, height in letterboxed pixels, then one score per class)
  3. keep scores >= conf, best class, non-maximum suppression (IoU 0.7, ultralytics' default),
     at most 300 boxes, then undo the letterbox -> boxes in the picture's pixels
The export (export_onnx.py) uses dynamic=True, so the same file serves 960 px (whole picture) and
640 px (slicing tiles). export_onnx.py checks that these boxes match the .pt model's.
"""
import numpy as np

PAD = 114


def letterbox(bgr, size, rect=True, stride=32):
    """(padded image, scale, (pad_left, pad_top)) - the same as ultralytics.LetterBox.
    rect=True (what ultralytics does with a .pt or a dynamic .onnx): pad only up to the next multiple
    of 32 - a 640 x 480 picture at 960 becomes 960 x 736, not 960 x 960. The network sees exactly
    the picture the .pt model sees, so the boxes and confidences match."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = size - nw, size - nh
    if rect:
        dw, dh = dw % stride, dh % stride
    dw, dh = dw / 2, dh / 2
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD, PAD, PAD))
    return img, r, (left, top)


def _nms(boxes, scores, iou):
    order = np.argsort(-scores)
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= iou]
    return np.array(keep, dtype=int)


class _Arr:
    """lets detect._boxes() call .cpu().numpy() on plain numpy, like on a torch tensor"""
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = _Arr(xyxy), _Arr(conf)
        self._n = len(conf)

    def __len__(self):
        return self._n


class _Result:
    def __init__(self, xyxy, conf):
        self.boxes = _Boxes(xyxy, conf)


class OnnxYolo:
    onnx = True

    def __init__(self, path, threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        self.path = path
        self.session = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def predict(self, images, conf=0.25, imgsz=960, iou=0.7, max_det=300, device=None, verbose=False):
        """images: one BGR array or a list of them -> list of results (like ultralytics' predict)"""
        if isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]
        out = []
        for bgr in images:
            img, r, (pl, pt) = letterbox(bgr, imgsz)
            x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
            pred = self.session.run(None, {self.input: x})[0][0]          # (4 + classes, N)
            scores = pred[4:].max(axis=0)
            m = scores >= conf
            cx, cy, w, h = pred[:4, m]
            s = scores[m]
            b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            if len(s):
                keep = _nms(b, s, iou)[:max_det]
                b, s = b[keep], s[keep]
                b = (b - [pl, pt, pl, pt]) / r                               # undo the letterbox
                H, W = bgr.shape[:2]
                b = np.clip(b, 0, [W, H, W, H])
            out.append(_Result(b.astype(float).reshape(-1, 4), s.astype(float)))
        return out
