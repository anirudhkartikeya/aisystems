# SEE YOU COMING: predictive pedestrian avoidance for an autonomous car

University of Florida · M.S. in AI Systems · course project, Fall 2026 · Pisipati Kartikeya Anirudh

**Report:** [documentation/SeeYouComing_Final_Report.pdf](documentation/SeeYouComing_Final_Report.pdf) ·
**Demo video:** [YouTube (5:30)](https://www.youtube.com/watch?v=W8RdyJ3Bw9c) ·
**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/anirudh98492/see-you-coming-demo) ·
**Models:** [huggingface.co/anirudh98492/see-you-coming](https://huggingface.co/anirudh98492/see-you-coming)

![Architecture](robot_nav_project/docs/architecture_v3_deployed.png)

## 1. Project title and overview

**The problem.** A pedestrian stepping off the kerb crosses a traffic lane in about three seconds. A self-driving car
that only reacts to where people are *now* steers into where they are about to be.

**What the system does.** SEE YOU COMING is a simulated self-driving car that **predicts where every pedestrian will
walk over the next 3.2 seconds** and plans around those predictions. Its camera feeds a YOLO11n detector; a Kalman
filter tracks each person; an LSTM predicts their paths from their recent movement and the street around them (kerb,
crossings, traffic); and a planner picks a safe path ten times a second. The same predictor also runs as a deployed web
service with guardrails and live monitoring.

**Who it is for.** Students and researchers working on autonomous driving and pedestrian safety: it is a complete,
reproducible testbed for the question "does prediction actually make the car safer, and does a learned predictor
beat simple physics once real perception error is in the loop?"

**Main results** (frozen evaluation on 100 fresh scenes, paired, exact statistics):
- Drives that touched a person: **52% without prediction → 2% with the LSTM** (camera only: 53% → 4%), p < 0.001.
- The faster the car, the more prediction matters: at 4 m/s, 72% vs 0.5%.
- Honest finding: the LSTM predicts 17–19% more accurately than constant-velocity physics offline, but in the car the
  two were equally safe. Perception, not the predictor, limits safety with a camera.
- Both models fit edge devices in 8-bit (YOLO 3.5 MB at 48 ms per picture on one CPU core; LSTM 113 KB).

All results, with tables: [robot_nav_project/README.md](robot_nav_project/README.md).

## 2. Repository contents

The course template names its folders `src/`, `deployment/`, `monitoring/`, `documentation/` and `videos/`. This
project keeps all its code in one folder, `robot_nav_project/`, because the simulator, training, evaluation and
service share one configuration file and many modules, and published links (Hugging Face model card, conference
handouts) point to it. The table shows which folder plays each role.

| Template role | Here | What is in it |
|---|---|---|
| `src/` (code, entry point, models, utilities, sample data) | [`robot_nav_project/`](robot_nav_project/) | Entry point [`main.py`](robot_nav_project/main.py); simulator (`simulation.py`, `world.py`, `pedestrians.py`, `traffic.py`, `robot.py`); perception (`yolo_perception.py`, `tracking.py`); brains (`brains.py`, `lstm_model.py`); planner (`planner.py`); training (`train_lstm.py`, `train_yolo.py`); evaluation (`run_eval.py`, `freeze.py`, `stats.py`, `health_check.py`); settings in `config.py` |
| models | [`robot_nav_project/results/onnx/`](robot_nav_project/results/onnx/), [`results/onnx_int8/`](robot_nav_project/results/onnx_int8/), `models/` | Trained LSTM v3 and YOLO11n as ONNX (float and 8-bit), with metadata; 3D models for the simulator |
| sample data | [`robot_nav_project/sample_data/`](robot_nav_project/sample_data/), [`demo_requests/`](robot_nav_project/demo_requests/) | 3 trajectory episodes, 9 labelled camera pictures, example API requests |
| `deployment/` | [`robot_nav_project/service/`](robot_nav_project/service/) and [`robot_nav_project/deploy/`](robot_nav_project/deploy/) | The FastAPI service and its `Dockerfile`; `docker-compose.yml`; CI workflow in [`robot_nav_project/ci/`](robot_nav_project/ci/) |
| `monitoring/` | [`robot_nav_project/deploy/`](robot_nav_project/deploy/) | `prometheus.yml`, `alerts.yml` (5 alert rules), Grafana provisioning and dashboard (15 panels) |
| `documentation/` | [`documentation/`](documentation/) | Project document (the AI System project template, Milestones 1–6), final report, IEEE-format report source, research findings, publication plan, one-pagers, runbooks |
| `videos/` | [`videos/`](videos/) | Demo screencast link, its script, and short clips |

## 3. System entry point

The entry point is [`robot_nav_project/main.py`](robot_nav_project/main.py). It starts each part of the system:
`python main.py --help` lists the sub-commands (`sim`, `replay`, `serve`, `test`, `load`, `health`, `eval`, `video`).

### Run locally

Requirements: macOS, Linux or Windows; Python **3.10**; conda recommended (PyBullet installs most reliably from
conda-forge). Tested on macOS arm64 with Python 3.10.20.

```bash
git clone https://github.com/anirudhkartikeya/aisystems.git
cd aisystems/robot_nav_project

# option A: a fresh environment with the pinned packages
conda create -n syc python=3.10 -y
conda activate syc
conda install -c conda-forge pybullet=3.25 -y
pip install -r requirements.txt

# option B: the exact environment used for the project
# conda env create -f environment.yml && conda activate aml

python main.py sim                                   # watch the car drive the town (opens a window)
python main.py sim --brain reactive                  # the same scene without prediction
python main.py sim --brain lstm --perception yolo --dataset-scene --seed 12   # camera + YOLO + LSTM
python main.py serve                                 # prediction API on http://localhost:8000 (docs: /docs)
python main.py test                                  # 15 automated tests of the API
```

No environment variables are required. Optional ones for the service: `RATE_LIMIT` (requests per second per client,
default 60, `0` turns it off), `ORT_THREADS` (ONNX Runtime threads, default 1), and `LSTM_ONNX` / `YOLO_ONNX` to serve
other model files, for example the 8-bit ones:
`LSTM_ONNX=results/onnx_int8/lstm_v3_int8.onnx YOLO_ONNX=results/onnx_int8/yolo_int8.onnx python main.py serve`.

The full datasets are not in the repository (about 650 MB); `make_data.py` and `make_yolo_data.py` regenerate them
from the same seeds. Every command is in [robot_nav_project/HOW_TO_RUN.md](robot_nav_project/HOW_TO_RUN.md).

### Run in containers

Requires Docker Desktop (or Docker Engine with Compose).

```bash
cd aisystems/robot_nav_project/deploy
docker compose up --build -d          # API :8000, Prometheus :9090, Grafana :3000
docker compose ps                     # three services, the API "healthy"
curl -s localhost:8000/health
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d @../demo_requests/walking.json
docker compose down                   # stop everything
```

## 4. Video demonstration

**▶ Watch the demo: [https://www.youtube.com/watch?v=W8RdyJ3Bw9c](https://www.youtube.com/watch?v=W8RdyJ3Bw9c)** (5:30, narrated; hosted on YouTube because of its size, see [videos/](videos/)).

It shows the containers starting from a terminal; real prediction requests and the car driving with them; the backend
(service logs and raw metrics); Prometheus and Grafana picking up the traffic; and the system under failure: a broken
track refused with HTTP 422, an out-of-range input answered by a guarded fallback, a request flood rate-limited with
HTTP 429, and a stopped service detected by Prometheus. Two short simulator clips are in `videos/`, and
[`videos/record_screencast.sh`](videos/record_screencast.sh) re-records the whole screencast automatically.

## 5. Deployment strategy

**Docker + Docker Compose**, with ONNX models and no GPU or PyTorch at run time.

- **Image** ([`robot_nav_project/service/Dockerfile`](robot_nav_project/service/Dockerfile)): `python:3.11-slim`, the
  service's requirements, the two ONNX models, a non-root user, a built-in health check and one uvicorn worker (so the
  in-memory metrics are not split across processes). About 172 MB compressed.
- **Stack** ([`robot_nav_project/deploy/docker-compose.yml`](robot_nav_project/deploy/docker-compose.yml)): the API,
  Prometheus and Grafana, with Grafana provisioned automatically (data source and dashboard).
- **API**: `POST /predict` (people's tracks → 3.2 s predictions), `POST /detect` (picture → people), `GET /health`,
  `/info`, `/metrics`, `/docs`. Guardrails: impossible input refused (HTTP 422); input outside the training range gets
  a straight-line fallback with a warning; the LSTM's own output is checked; a per-client rate limit (HTTP 429).
- **CI/CD** ([`robot_nav_project/ci/see-you-coming.yml`](robot_nav_project/ci/see-you-coming.yml)): a GitHub Actions
  workflow that runs the tests, builds and smoke-tests the image, and publishes it to GitHub's container registry. To
  enable it, copy it to `.github/workflows/`.
- **Also deployed:** the models and a model card on Hugging Face, and a static in-browser demo (ONNX Runtime Web).

Build the image alone: `cd robot_nav_project && docker build -f service/Dockerfile -t see-you-coming:1.0 .`

## 6. Monitoring and metrics

**Prometheus** scrapes `/metrics` every 5 seconds and evaluates the alert rules in
[`alerts.yml`](robot_nav_project/deploy/alerts.yml); **Grafana** shows the dashboard "SEE YOU COMING service" at
`http://localhost:3000` (local default login, set in `docker-compose.yml`). Start it with `docker compose up` (section 3)
and send traffic with `python main.py load --seconds 120`.

| Metric | What it tells you | When to act |
|---|---|---|
| `syc_request_seconds` (latency per endpoint, p50/p95/p99) | Whether answers arrive in time; the car plans every 100 ms | Alert **SlowPredictions**: `/predict` p95 above 100 ms for 5 minutes |
| `syc_requests_total` (by endpoint and HTTP status) | Traffic and errors | Alert **HighErrorRate**: more than 1% of requests return 5xx for 5 minutes |
| `up` (Prometheus scrape) | Whether the service answers at all | Alert **ServiceDown**: down for 1 minute |
| `syc_predictions_total` (by source: LSTM, motion gate, fallback) | Which path answered each person | Alert **FallbackShare**: over half the people have too little history for the LSTM (tracks breaking up upstream?) |
| `syc_guardrail_total` (by kind) | Refused inputs, out-of-range fallbacks, LSTM output fallbacks, rate limiting | Alert **GuardrailSpike**: over 20% of people answered by a guardrail fallback (data drift or a broken client) |
| `syc_model_seconds` | Time inside each ONNX network (the LSTM about 0.48 ms) | A rise with flat traffic points to the host (CPU contention) |
| `syc_people_per_request`, `syc_prediction_speed_mps` | Input load and the speeds being predicted | A shift in predicted speeds is an early sign of input drift |
| `syc_detections_per_image`, `syc_detection_confidence` | What the detector finds and how sure it is | Falling confidence suggests new conditions (lighting, camera) |

Measured: 2,247 requests at 18.7 per second with p95 6.5 ms end to end and 0 errors; inside the service p95 4.2 ms.

## 7. Project documentation

- **AI System project document** (the course template completed over the semester, Milestones 1–6):
  [PDF](documentation/SeeYouComing_Project_Document_Milestones1-6.pdf) · [Word](documentation/SeeYouComing_Project_Document_Milestones1-6.docx)
- **Project report:** [documentation/SeeYouComing_Final_Report.pdf](documentation/SeeYouComing_Final_Report.pdf)
- **IEEE-format report** (LaTeX source for Overleaf, IEEEtran conference template):
  [documentation/SeeYouComing_IEEE_Report_Overleaf.zip](documentation/SeeYouComing_IEEE_Report_Overleaf.zip)
- Research findings summary, publication plan, one-pagers and runbooks: [documentation/](documentation/)
- Technical README with every result: [robot_nav_project/README.md](robot_nav_project/README.md)
- Every command: [robot_nav_project/HOW_TO_RUN.md](robot_nav_project/HOW_TO_RUN.md)
- The prediction API: [robot_nav_project/service/README.md](robot_nav_project/service/README.md)
- Earlier coursework in this project: the First Model Exploration notebook
  [robot_nav_project/training_experiments.ipynb](robot_nav_project/training_experiments.ipynb) with its results in
  `robot_nav_project/results/`.

## 8. Version control practices

- **Single developer, one branch.** All work was done by me on `main` in this repository, so there were no feature
  branches or pull requests to merge. Each commit is one finished, tested step with a descriptive message (more than 20 commits
  from October to December), for example "Kalman tracking filter, LSTM v3 trained on noisy filtered tracks" and
  "API guardrails: input limits, out-of-range fallback, output check, rate limit".
- **How I reviewed my own changes before committing:**
  - `python main.py health`: 43 simulator checks, including that the same scene twice gives the same result and that
    older results come back exactly when new features are switched off;
  - `python main.py test`: 15 automated tests of the API;
  - `freeze.py`: before each evaluation, the SHA-256 of every driving file, the configuration and the model are stored,
    and the evaluation refuses to run if anything changed;
  - `git diff` and `git status` before each commit, checking that no large data, personal files or credentials were added.
- **Kept out of Git** (see `.gitignore`): datasets, step logs and camera frames (regenerated by scripts), caches, local
  configuration and personal documents. No credentials are in the code, history or videos.
- **Help received.** Course feedback from Professor Andrea Ramirez Salgado and the project guide shaped the evaluation
  design (paired seeds, frozen evaluations, exact intervals). I used Claude (Anthropic), an AI assistant, as a coding
  and writing assistant throughout the project: for code, debugging, experiment scripts and documentation drafts. I
  directed the work, ran the experiments and checked the results; the motion gate and wobble rule are my own ideas.

## 9. Not applicable

- **Separate `src/`, `deployment/` and `monitoring/` folders:** not used, because the project lives in one folder that
  shares a configuration and modules across the simulator, training, evaluation and service (see section 2 for the
  mapping). Moving files would also break links already published on Hugging Face and on conference handouts.
- **Kubernetes:** not used, because the service is a single stateless container whose load fits one instance; Docker
  Compose covers the API, Prometheus and Grafana together.
- **The full datasets in Git:** not included because of their size (about 650 MB). A sample is in
  `robot_nav_project/sample_data/`, and the scripts regenerate the full data exactly.
- **Real-world data and hardware:** not used; this is a simulation study. Testing on real pedestrian data (ETH/UCY)
  and a small real car is future work.
