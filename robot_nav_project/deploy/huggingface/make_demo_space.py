"""deploy/huggingface/make_demo_space.py - builds the FREE Hugging Face Space (static) with the in-browser demo, in
hf_demo/ (outside git). The LSTM runs in the visitor's browser with ONNX Runtime Web: no server, no cost.

    python deploy/huggingface/make_demo_space.py
    python -m http.server 8000 --directory hf_demo           # try it first: http://localhost:8000
    hf upload anirudh98492/see-you-coming-demo hf_demo . --repo-type space

The page's pre-processing (deploy/huggingface/demo/logic.js) gives the same model inputs, motion-gate and wobble
decisions as service/predictor.py: checked on 350 pedestrians (test_logic.mjs with cases*.json).
"""
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEMO = os.path.join(ROOT, "deploy", "huggingface", "demo")
OUT = os.path.join(ROOT, "hf_demo")
README = """---
title: See You Coming
emoji: 🚶
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: Where will this pedestrian walk next? LSTM in your browser
---

# See You Coming: pedestrian path prediction in the browser

Pick a scene or draw a path. The LSTM v3 from the SEE YOU COMING project predicts the next 3.2 s, next to
constant velocity, with the project's motion gate and wobble flag (ideas by Anirudh). It runs in your browser with ONNX Runtime Web.

Models and model card: https://huggingface.co/anirudh98492/see-you-coming ·
code and evaluation: https://github.com/anirudhkartikeya/aisystems (robot_nav_project/). Simulation only.
"""


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    for f in ("index.html", "app.js", "logic.js"):
        shutil.copy2(os.path.join(DEMO, f), OUT)
    for f in ("lstm_v3.onnx", "lstm_v3.json"):
        shutil.copy2(os.path.join(ROOT, "results", "onnx", f), OUT)
    open(os.path.join(OUT, "README.md"), "w").write(README)
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    print(f"Demo Space ready in {OUT} ({size / 1e3:.0f} kB, {len(os.listdir(OUT))} files)")
    print("Try it:   python -m http.server 8000 --directory hf_demo    then open http://localhost:8000")
    print("Upload:   hf upload anirudh98492/see-you-coming-demo hf_demo . --repo-type space")


if __name__ == "__main__":
    main()
