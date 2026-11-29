"""deploy/huggingface/make_model_repo.py - builds a Hugging Face MODEL repository (free) with the project's ONNX models,
in hf_model/ (outside git: it holds copies of the model files).

    python deploy/huggingface/make_model_repo.py
    hf auth login                                                   # once, with your own token
    hf upload anirudh98492/see-you-coming hf_model .                # creates the model repo if it does not exist

Contents: LSTM v3 (pedestrian trajectory prediction) and YOLO11n day + night (person detection) as ONNX, the LSTM's
settings file, the minimal code to run them (service/predictor.py, yolo_onnx.py) and a model card (README.md).
"""
import hashlib
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "hf_model")
FILES = {"results/onnx/lstm_v3.onnx": "lstm_v3.onnx",
         "results/onnx/lstm_v3.json": "lstm_v3.json",
         "results/onnx/yolo11n_sim_960_night.onnx": "yolo11n_sim_960_night.onnx",
         "results/onnx/yolo11n_sim_960_night.json": "yolo11n_sim_960_night.json",
         "results/onnx/export_report.txt": "export_report.txt",
         "service/predictor.py": "code/predictor.py",
         "yolo_onnx.py": "code/yolo_onnx.py",
         "docs/architecture.png": "architecture.png"}

CARD = """---
tags:
- onnx
- trajectory-prediction
- pedestrian-detection
- autonomous-driving
- lstm
- yolo
- simulation
library_name: onnx
pipeline_tag: object-detection
---

# SEE YOU COMING: pedestrian trajectory prediction (LSTM) and person detection (YOLO11n)

These are the two neural networks of **SEE YOU COMING**, a simulated self-driving car that predicts where pedestrians will walk.
They are exported to ONNX, so they run with ONNX Runtime alone (no PyTorch, no GPU).

**Try it in your browser:** [anirudh98492/see-you-coming-demo](https://huggingface.co/spaces/anirudh98492/see-you-coming-demo)

**Code, simulator, evaluation and a Docker service with Prometheus and Grafana:**
[github.com/anirudhkartikeya/aisystems](https://github.com/anirudhkartikeya/aisystems) (folder `robot_nav_project/`)

By Kartikeya Anirudh Pisipati, University of Florida, M.S. AI Systems (Fall 2026).

> **Simulation only.** Both models were trained and evaluated in a PyBullet town simulation. They are not validated on real streets or real camera images.

![architecture](architecture.png)

## Files

| File | What it is |
|---|---|
| `lstm_v3.onnx` | LSTM v3: a pedestrian's next 3.2 s (8 points, 0.4 s apart) from their last 2.8 s, plus 33 context features |
| `lstm_v3.json` | its settings: history length, step, input scale, context mean and std, input and output shapes |
| `yolo11n_sim_960_night.onnx` | YOLO11n person detector, fine-tuned on simulator camera pictures (day + night), input size 960 px |
| `code/predictor.py` | ready-to-use wrapper: LSTM or constant velocity, the motion gate and the wobble flag; also the YOLO detector |
| `code/yolo_onnx.py` | YOLO pre- and post-processing with ONNX Runtime only (letterbox, NMS) |
| `export_report.txt` | proof the ONNX models give the same answers as the PyTorch originals |

SHA-256:
{hashes}

## LSTM v3: trajectory prediction

- **Input:**
  - `x`: shape (people, 7, 35), float32. These are the 7 steps between 8 history points (0.4 s apart) divided by `scale`, then the 33 normalised context features: kerb, nearest crossing and its light, nearest car, the robot car, and the 3 nearest people.
  - `cv`: shape (people, 8, 2). This is the constant-velocity guess.
- **Output:** `offsets`, shape (people, 8, 2), in metres: the future positions relative to the last seen point.
- **The model predicts a correction to constant velocity.** It was trained on noisy, Kalman-filtered tracks, with camera noise of 0–0.3 m.
- **Context matters.** Give the model the 33 context numbers (formulas in the project's `lstm_features.py`).
  - With 0 for the normalised context (the training average, what `code/predictor.py` uses when no context is given), the predictions get noticeably worse and depend on the walking direction.
  - Example, a person walking at 1.3 m/s: the error 3.2 s ahead is 0.55–2.88 m depending on the direction. With a real street context it is 0.13–0.65 m for people crossing the road.
  - The in-browser demo computes the context for its street.

**Offline accuracy** (56,021 validation examples, error 3.2 s ahead):

| Input | Constant velocity | LSTM v3 |
|---|---|---|
| clean tracks | 1.245 m | 1.010 m |
| 0.3 m camera noise, Kalman-filtered | 2.563 m | 1.176 m |
| the car's real camera errors (held out) | 3.148 m | 1.866 m |

**In the car (final evaluation v6, 100 fresh seeds, frozen code, paired with the same seeds):**
- **Prediction is what makes the car safe.** With simulator positions, runs touching a person fall from 52% (reactive) to 1% (constant velocity) and 2% (LSTM).
- **With the car's own camera, the LSTM drives no better than constant velocity:** 94 vs 97 successful runs, p = 0.375, no difference detected. Perception error, not the predictor, limits safety with a camera.
- **Latency:** the LSTM takes 0.48 ms (p95) inside the web service. A full request with 1–8 people takes 6.5 ms (p95).

## YOLO11n: person detection

- Trained on 2,717 auto-labelled simulator pictures, then fine-tuned on day + night / shadow / dark-clothes pictures.
- Day model at 960 px: precision 0.90, recall 0.84, mAP50 0.91.
- Day + night model: recall 0.88 by day and 0.80 at night.
- Input: one RGB picture, letterboxed to a multiple of 32 (dynamic shape). Use `code/yolo_onnx.py`.
- LIME check: hiding the 3 most important image regions drops confidence from 0.70 to 0.14, against 0.68 for 3 random regions. The detector looks at the person.

## Use

```python
# pip install onnxruntime numpy opencv-python-headless
from predictor import TrajectoryPredictor          # code/predictor.py, with lstm_v3.onnx and lstm_v3.json beside it
p = TrajectoryPredictor(onnx_path="lstm_v3.onnx")
history = [[0.1 * k, 1.2 * 0.1 * k, 0.0] for k in range(30)]   # [t, x, y]: 3 s walking at 1.2 m/s
result, _, _ = p.predict([{"id": "p1", "history": history}], brain="lstm", motion_gate=True)
print(result[0]["source"], result[0]["xy"][-1])     # 'lstm', where the person will be in 3.2 s
```

## Limitations

- **Simulated people, traffic and pictures only.** One town and one camera (1.3 m high, 90 degrees). Not tested on public datasets (ETH/UCY) or real images.
- **The LSTM's offline advantage did not carry over to driving with a camera.** A version trained on replayed real camera errors (v4) was better offline but worse in the car, so it is not published here.
- **Not a safety-certified component.** It is for research and teaching.
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    hashes = []
    for src, dst in FILES.items():
        s = os.path.join(ROOT, src)
        if not os.path.exists(s):
            raise SystemExit(f"missing {src}")
        d = os.path.join(OUT, dst)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(s, d)
        if dst.endswith(".onnx"):
            hashes.append(f"- `{dst}`: `{sha(s)}`")
    open(os.path.join(OUT, "README.md"), "w").write(CARD.replace("{hashes}", "\n".join(hashes)))
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(OUT) for x in fs)
    print(f"Model repository ready in {OUT} ({size / 1e6:.1f} MB)")
    print("Upload:  hf upload anirudh98492/see-you-coming hf_model .")


if __name__ == "__main__":
    main()
