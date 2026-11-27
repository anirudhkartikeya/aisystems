"""deploy/huggingface/make_space.py - builds a ready-to-upload Hugging Face Space (Docker type) for the
prediction service, in hf_space/ (outside git: it holds copies of the model files).

    python deploy/huggingface/make_space.py
    # then, once:  pip install huggingface_hub  and  huggingface-cli login
    huggingface-cli upload <your-name>/see-you-coming hf_space . --repo-type space

The Space runs the same Docker image as deploy/ (FastAPI on port 7860, Hugging Face's default) and shows
the interactive API page (/docs). Large files (the 10.9 MB YOLO model) are uploaded with LFS automatically.
"""
import hashlib
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "hf_space")
FILES = ["service/__init__.py", "service/predictor.py", "service/app.py", "service/requirements.txt",
         "service/test_service.py", "service/load_test.py", "service/README.md", "yolo_onnx.py",
         "results/onnx/lstm_v3.onnx", "results/onnx/lstm_v3.json", "results/onnx/yolo11n_sim_960_night.onnx"]

README = """---
title: SEE YOU COMING
emoji: 🚗
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Pedestrian trajectory prediction (LSTM) and person detection (YOLO) for a simulated car
---

# SEE YOU COMING: pedestrian prediction service

The models of the SEE YOU COMING project, a simulated town car that predicts where pedestrians will walk.

- **`POST /predict`**: past positions → the next 3.2 s.
  - Brains: LSTM v3 or constant velocity.
  - Motion gate and wobble flag: Anirudh's ideas.
- **`POST /detect`**: a camera picture → people found by YOLO11n.
  - Trained on the simulator's camera, so it works best on simulator-like pictures.

Open **/docs** (the link at the top of this page, or add `/docs` to the Space address) to try them.

**Simulation only.** Everything was trained and evaluated in a PyBullet town. Nothing here is validated on real streets.

Model files (SHA-256):
{hashes}
"""

DOCKERFILE = """FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ORT_THREADS=1
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app
COPY --chown=user service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt
COPY --chown=user . .
USER user
EXPOSE 7860
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "7860"]
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    hashes = []
    for f in FILES:
        src = os.path.join(ROOT, f)
        if not os.path.exists(src):
            raise SystemExit(f"missing {f}")
        dst = os.path.join(OUT, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        if f.endswith(".onnx"):
            hashes.append(f"- `{os.path.basename(f)}`: `{sha(src)}`")
    open(os.path.join(OUT, "README.md"), "w").write(README.format(hashes="\n".join(hashes)))
    open(os.path.join(OUT, "Dockerfile"), "w").write(DOCKERFILE)
    open(os.path.join(OUT, ".gitattributes"), "w").write("*.onnx filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(OUT) for x in fs)
    print(f"Space ready in {OUT} ({size / 1e6:.1f} MB, {len(FILES) + 3} files)")
    print("Upload:  huggingface-cli upload <your-name>/see-you-coming hf_space . --repo-type space")


if __name__ == "__main__":
    main()
