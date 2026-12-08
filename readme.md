# SEE YOU COMING: predictive pedestrian avoidance for an autonomous car

A simulated self-driving car that **predicts where people are going** instead of only reacting to where they are now.

The project covers the whole stack:
- a PyBullet town simulator;
- perception from the car's own camera (YOLO11n, ground-plane ranging, Kalman tracking);
- three swappable prediction "brains";
- one shared motion planner;
- a trained LSTM trajectory predictor;
- a frozen, paired, fresh-seed evaluation;
- a deployed prediction service (FastAPI, Docker, Prometheus, Grafana).

University of Florida, M.S. AI Systems, course project (Fall 2026), by Pisipati Kartikeya Anirudh.

**All the code is in [`robot_nav_project/`](robot_nav_project/).** Run every command below from that folder (`cd robot_nav_project`). Live demo: [huggingface.co/spaces/anirudh98492/see-you-coming-demo](https://huggingface.co/spaces/anirudh98492/see-you-coming-demo).

**Final report (PDF):** [robot_nav_project/docs/SeeYouComing_Final_Report.pdf](robot_nav_project/docs/SeeYouComing_Final_Report.pdf)

**Models on Hugging Face:** [anirudh98492/see-you-coming](https://huggingface.co/anirudh98492/see-you-coming) (LSTM v3 and YOLO11n as ONNX, with a model card).

![Architecture](robot_nav_project/docs/architecture.png)

## Results: final evaluation v6

The v6 evaluation:
- uses **100 fresh seeds (3300–3399)**, never run before;
- was run **once, after a freeze** (hash of every driving file, config and model);
- drove **500 runs**;
- gives every brain the **same seeds**, so all comparisons are paired.

Intervals are exact (Clopper-Pearson). Paired tests are exact McNemar.

**Simulator positions** (the brains see people perfectly within the camera's view):

| Brain | Successful runs | Runs touching a person (95% interval) |
|---|---|---|
| Reactive (people stay where they are now) | 48 | 52% [41.8, 62.1] |
| Constant velocity | 99 | 1% [0.0, 5.4] |
| LSTM v3 | 98 | 2% [0.2, 7.0] |

**Camera only** (camera, YOLO, feet-on-ground ranging and Kalman tracking):

| Brain | Successful runs | Runs touching a person | Timeouts |
|---|---|---|---|
| Constant velocity | 97 | 2 | 0 (1 run hit a car) |
| LSTM v3 | 94 | 4 | 2 |

- **Prediction is what makes the car safe.** Runs touching a person drop from 52% to 1–2% (−50 points, p < 0.001). The same result held in v4 and v5.
- **LSTM vs constant velocity: no difference detected,** with simulator positions or with the camera:
  - touching: +2.0 points [−2.8, +7.5], p = 0.625;
  - not successful: +3.0 [−1.9, +8.9], p = 0.375.

  200 untuned training seeds agree: 192 vs 193 successful. "No difference detected" is not the same as "equal".
- **Offline the LSTM is better, in the car it is not.**
  - On clean tracks its 3.2 s error is 19% lower than constant velocity's (1.01 vs 1.25 m).
  - With camera tracks, while driving, its error is the same (2.42 vs 2.40 m). Perception error, not the predictor, limits safety with a camera.
- **The LSTM's camera driving improved over v5:** 91% → 94% successful, timeouts 5 → 2. In v5 it was clearly worse than constant velocity (p = 0.008); in v6 no difference is detected.
- **The LSTM's 2 timeouts are a planner limit, not prediction.** Both are the same deadlock: the car stopped right beside a person standing at its front corner, and the planner cannot reverse. Replays of the two seeds confirmed this.

## How it works

Every 0.1 s:

1. **Perception** (`perception.py`, `yolo_perception.py`):
   - The camera feeds YOLO11n, whose boxes are ranged from where the feet touch the ground. Near-range sensors cover the first 3 m.
   - A Kalman filter (`tracking.py`) tracks each person.
2. **Brain** (`brains.py`) predicts where each person will be over the next 3.2 s:
   - **Reactive:** where they are now.
   - **Constant velocity:** where they will be at their current speed.
   - **LSTM v3:** 2.8 s of history plus 33 context features (kerb, crossing and its light, nearby cars and people). It predicts a correction to constant velocity and was trained on noisy, Kalman-filtered tracks.
3. **Planner** (`planner.py`, the same for every brain): scores lane offsets and speed profiles 4 s ahead against the predicted people and the cars. It keeps a 0.5 m surface gap and drives the cheapest safe path.
4. **Safety rules found by failure analysis** (all are switches in `config.py`, on since v6):
   - **Motion gate** (idea: Anirudh): a person who moved no more than 0.25 m in 0.5 s is predicted to stay put. LSTM v3 otherwise predicts a 0.7 m drift for people standing still, and the car waits for ever.
   - **Wobble rule** (idea: Anirudh): if the person the car gives way to stopped and started, or turned back, in the last 2 s, the car waits. It sets off only after 1 s of steady walking or standing still, then starts gently.
   - **Stop further back:** the car stops 2.5 m from someone standing in its lane, so it has room to steer round.
   - **Goal zone:** a car that stopped beside the goal after a last swerve counts as arrived.
5. **Metrics** (`metrics.py`): contacts and near misses use one surface-gap definition everywhere. `contacts_moving` also separates contacts where the car was moving from people walking into a standing car.

## Deployment

The models run as a web service outside the simulator. It uses ONNX Runtime only (no PyTorch, no GPU).

| Part | Result |
|---|---|
| API (`service/`): `/predict`, `/detect`, `/health`, `/info`, `/metrics` | same predictions as the car's LSTM within 0.5 mm; 11/11 tests |
| Docker image (`service/Dockerfile`) | 172 MB compressed (658 MB unpacked), non-root, health check |
| Load test (120 s, 1–8 people per request) | 2,247 requests at 18.7/s; p50 4.9 ms, p95 6.5 ms, p99 8.1 ms; 0 errors |
| Inside the service (Prometheus) | p95 4.2 ms per request; the LSTM itself 0.48 ms |
| Monitoring (`deploy/`) | Prometheus with 4 alert rules, Grafana dashboard with 14 panels |

The car plans every 100 ms, and even the slowest 1% of requests use under a tenth of that.

```bash
cd deploy && docker compose up --build        # API :8000, Prometheus :9090, Grafana :3000 (admin/admin)
python service/load_test.py --seconds 120     # traffic for the dashboard
```

![Grafana dashboard under load](robot_nav_project/docs/grafana_dashboard_v6.png)

## What did not work (also in the paper)

- **LSTM v4.** It was trained on 34,527 windows of the car's *real* camera error. Offline it was 27% better than v3 on held-out real errors (1.36 vs 1.87 m). In the car it was worse: 116 vs 120/120 on dev seeds, with 3 contacts.
  - Recorded errors added to clean tracks miss how real error depends on the motion: the tracker lags exactly when people start, stop or turn.
  - Lesson: only closed-loop tests decide.
- **Tighter steering when stuck:** fixed one seed and broke others.
- **An "unstick" rule for the deadlock:** 4 versions, and none freed the car without reversing.
- **Tuning on dev seeds is optimistic:** 120/120 on dev, 96% on untuned seeds with the same code.

## Further experiments (December 2026, Nelms IoT Conference)

Run after v6, on training and fresh seeds, with the frozen v6 car unless stated. New settings are all off by default, so v6 is unchanged.

**Speed study** (`stress_test.py --set CAR_MAX_SPEED=... ROBOT_MAX_SPEED=...`, eval seeds 3000–3199, 200 paired scenes per speed). Runs touching a person:

| Car speed | Reactive | Constant velocity | LSTM |
|---|---|---|---|
| 2 m/s | 49.5% | 0.5% | 0.5% |
| 3 m/s | 60.0% | 0.5% | 1.0% |
| 4 m/s | 71.5% | 1.0% | 0.5% |

**Edge: 8-bit models** (`quantize_models.py`, `edge_benchmark.py`; ONNX Runtime, laptop CPU; files in `results/onnx_int8/`, numbers in `results/edge/`):

| Model | Size | 1 thread | Accuracy |
|---|---|---|---|
| YOLO11n float → INT8 | 10.9 → 3.5 MB | 126 → 48 ms | recall 86.1 → 87.1% day, 80.5 → 80.7% night; precision −3–4 points |
| LSTM v3 float → INT8 (30 people) | 415 → 113 KB | 0.37 → 0.18 ms | within 0.064 m at 3.2 s |

**Where camera error comes from** (`camera_error_sources.py`, 200 drives, 627,684 track-moments). A person in view and detected is placed within a median 0.20 m. About 70% of errors over 1 m are people outside the picture, beside or behind the car; ghost tracks cause 29%.

**Seeing more of the street** (`overnight_camera.sh`, training seeds 5000–5099, LSTM, camera, paired):

| Same 100 camera drives | Successful | Contacts | Near misses / drive | Prediction error at 3.2 s |
|---|---|---|---|---|
| Front camera (v6 car) | 98 | 1 | 0.16 | 2.48 m |
| + better tracker (`TRACK_SECOND_PASS`, `TRACK_MERGE_DUPLICATES`) | 97 | 2 | 0.24 | 2.35 m |
| + wide-angle lens (`CAMERA_FOV=80`, ~96° across) | 99 | 0 | 0.05 (p = 0.013) | 2.47 m |
| + roadside sensors at crossings (`INFRA_SENSORS`) | 86 | 0 | 0.07 | 1.39 m |
| + roadside sensors + crossing rule (`ZEBRA_STILL_CLEAR`) | 99 | 0 | 0.09 | 1.49 m (−40%) |

The first roadside-sensor version caused 14 stand-offs (the car stopped for a person waiting on the far side of a zebra, who waited for the car); `ZEBRA_STILL_CLEAR` brought them to 1.

**360° lidar and blind-spot watch, early test** (`quick_lidar.sh`, 3 seeds where the v6 car had close calls; the 100-drive version is `overnight_lidar.sh`, not yet run). `LIDAR_360` sees every person within 30 m unless a building, car, bus stop or tree blocks the line of sight. `BLIND_SPOT_WATCH` trusts the first sighting of anyone appearing close to the car or next to a parked car, bus stop or tree.

| 3 seeds | Near misses | Mean closest gap | Prediction error |
|---|---|---|---|
| Front camera | 4 | 0.38 m | 2.45 m |
| + 360° lidar | 0 | 0.78 m | 1.17 m |
| + lidar + blind-spot watch | 0 | 0.86 m | 1.19 m |

3 seeds only, chosen for their close calls: an early result, not a test.

**Demo and tooling:** `record_demo.py` (headless demo videos with overlays, `--set`, `--tag`), `demo_replay.py` (records a drive, then replays it smoothly in the GUI), `demo_gui.py`, `demo_requests/` (example API requests), `ci/see-you-coming.yml` (GitHub Actions: tests, Docker build, publish; copy it to `.github/workflows/` to enable). Conference material in `docs/`: research findings, one-pagers, runbook, pitch and Q&A.

## Reproducible evaluation

- **Seed blocks:**
  - dev 0–19 and 100–199 (tuning, diagnosis);
  - training 5000–5199;
  - evaluation 3000–3199 (v4), 3200–3299 (v5) and 3300–3399 (v6). Each evaluation block is run once, after a freeze.
- **`freeze.py`** stores the SHA-256 of every driving file, the full config and the model. **`run_eval.py`** refuses to run if anything changed.
- **`health_check.py`** runs 43 checks, including that the same scene twice gives the same result, and that the old v3 results come back exactly with the new parts switched off.
- **`record_runs.py`** saves a 0.1 s step log of every run: the car, every track, every true person, and every prediction. With `--diagnose-after v6`, it replays seeds of a finished, frozen evaluation; the replays matched v6 exactly.
- **Statistics** (`stats.py`): exact Clopper-Pearson intervals, Newcombe paired intervals, exact McNemar tests.

## Trustworthiness

| Check | What it showed |
|---|---|
| LIME on YOLO (`explain_yolo_lime.py`) | Hiding the 3 most important regions drops confidence 0.70 → 0.14, against 0.68 for 3 random ones. The detector looks at the person. |
| LSTM input importance (`explain_lstm.py`) | Movement history matters most, then road and crossing context. |
| Stress test (`stress_test.py`) | Position noise, missed detections and delay, per brain. |
| Real camera error (`extract_camera_errors.py`) | Median 0.25 m but mean 0.93 m, 28% of moments over 1 m off. Worst at 5–10 m. |

## Run it

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate aml

python run_sim.py                        # watch the car drive the town (default brain: predictive)
python run_sim.py --brain lstm           # or: reactive
python run_sim.py --headless             # no window; a report is saved in run_reports/
```

[HOW_TO_RUN.md](robot_nav_project/HOW_TO_RUN.md) has every command: datasets, training, recordings, the evaluation, the service and Docker.

Large data is not in the repository: `trajectories/`, `dataset*/`, step logs (`*.csv.gz`), camera frames. It can be regenerated with the `make_*` scripts and `record_runs.py`, and the manifests' SHA-256 values verify the result.

## Limitations

- **Simulation only.** The people, traffic and camera images are simulated, and YOLO is trained and tested on the same renderer.
- **One town, one route.** Five scripted crossers plus random pedestrians and traffic.
- **The planner cannot reverse.** It can deadlock beside a person standing at its front corner (3 runs seen).
- **The simulated pedestrians do not avoid a standing car.**
- **Roadside sensors and lidar are idealised:** no network delay or packet loss, and the lidar finds people perfectly when in line of sight.
- **Small differences can't be detected.** With 100–200 seeds, differences of a few percentage points are below what the tests can see.

## Tech

Python · PyTorch · ONNX Runtime · Ultralytics YOLO11 · PyBullet · NumPy · pandas · FastAPI · Docker · Prometheus · Grafana · LIME · Blender (scripted 3D models)

## Course assignments in this project

- **First Model Exploration:** `robot_nav_project/training_experiments.ipynb` (the assignment notebook), with
  `results/experiments.csv`, `results/summary_note.txt` and the plots in `results/`. The dataset is regenerated with
  `python make_data.py --episodes 500`. The LSTM in that notebook was the first training sample; it has since been
  retrained (LSTM v2, then v3) and now drives the car.
- **Milestone reports and the final report:** the final project report is
  [robot_nav_project/docs/SeeYouComing_Final_Report.pdf](robot_nav_project/docs/SeeYouComing_Final_Report.pdf).

