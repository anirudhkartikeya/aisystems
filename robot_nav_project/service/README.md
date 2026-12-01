# SEE YOU COMING: prediction service

This is a small web service that serves the project's models outside the simulator. It needs no PyTorch, no PyBullet and no GPU. It uses only ONNX Runtime on the CPU.

| Endpoint | What it does |
|---|---|
| `POST /predict` | Takes people's past positions and returns where they will be over the next 3.2 s, one point every 0.4 s. It uses LSTM v3 or constant velocity, plus the motion gate and the wobble flag. |
| `POST /detect` | Takes a camera picture and returns the people YOLO11n finds: box, confidence and the feet point used for ranging. |
| `GET /health` | Shows whether the service is up, which model files it loaded (with SHA-256) and its uptime. |
| `GET /info` | Lists what the models expect and return, plus the service's limits. |
| `GET /metrics` | Serves the Prometheus metrics (described below). |
| `GET /docs` | Opens an interactive page where you can try every endpoint in the browser. |

The service runs exactly the network the car drives with. On a dev run (seed 3), its answers matched the car's LSTM brain to within 0.5 mm (rounding only), across 23 predictions.

## Run it

**Without Docker**, from the project folder:

```bash
pip install -r service/requirements.txt
python -m pytest service/test_service.py -q       # 11 checks
uvicorn service.app:app --port 8000               # then open http://localhost:8000/docs
```

**With Docker**, also from the project folder:

```bash
docker build -f service/Dockerfile -t see-you-coming:1.0 .
docker run --rm -p 8000:8000 see-you-coming:1.0
```

**With monitoring** (API, Prometheus and Grafana):

```bash
cd deploy && docker compose up --build
python ../service/load_test.py --seconds 120 --rate 20      # in a second Terminal
```

Then open:
- Grafana at http://localhost:3000 (login `admin` / `admin`) and choose the dashboard **SEE YOU COMING service**;
- Prometheus at http://localhost:9090.

## Example request

```bash
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "brain": "lstm", "motion_gate": true,
  "people": [{"id": "p1", "history": [[0.0, 0.0, 0.0], [0.5, 0.6, 0.0], [1.0, 1.2, 0.0],
             [1.5, 1.8, 0.0], [2.0, 2.4, 0.0], [2.5, 3.0, 0.0], [3.0, 3.6, 0.0]]}]}'
```

Each person comes back with these fields:
- `xy`: the 9 predicted points (the first is the current position);
- `times`: the time of each point;
- `source`: which path answered — `lstm`, `cv`, `cv_fallback` (less than 2.8 s of history) or `motion_gate` (standing still, so "stays put");
- `context`: whether the LSTM got its 33 context numbers or used the training average;
- `wobbling`: whether the person is unsteady.

## What the service does (and does not do)

- **Input is a ground-plane track.**
  - Each history point is `[t, x, y]`: time in seconds, position in metres in any fixed frame.
  - In the car, the tracker (`perception.py`, using camera + YOLO + ground ray + Kalman filter) produces these points.
  - A client of the service must do its own tracking. `/detect` gives the feet point in pixels; turning it into metres needs the camera's height and angle.
- **Context.**
  - In the car, the LSTM also sees the kerb, the nearest crossing and its light, the nearest car, the robot car and the 3 nearest people.
  - A client can send these as `context`: 7 rows of 33 raw numbers, in the order of `lstm_features.NAMES`.
  - Without them, the service uses the training average, and the answer says `"context": "training average"`.
  - Measured: without context the LSTM is noticeably weaker and depends on the walking direction. A walker at 1.3 m/s has a 3.2 s error of 0.55–2.88 m depending on the direction; with a real street context it is 0.13–0.65 m for people crossing. Send context when you can, or use `"brain": "cv"`.
- **Motion gate (Anirudh's idea).** A person who moved no more than 0.25 m in the last 0.5 s is predicted to stay put. The service is stateless, so it cannot keep the car's 0.5 s hold after someone is seen moving.
- **Wobble flag (Anirudh's idea).** A person is flagged when, in the last 2 s, they both walked (faster than 0.6 m/s) and stood (slower than 0.2 m/s), or turned back, and in the last 1 s they have neither walked steadily nor stood still. In the car, the planner waits for such a person if it is giving way to them.
- **Simulation only.** The models were trained and tested in the project's PyBullet town. They are not validated on real streets.

## Guardrails

The service checks what comes in and what the model gives back. Every guardrail action is counted in `syc_guardrail_total{kind}`.

| Layer | Check | What the client gets | `kind` |
|---|---|---|---|
| 1. Refuse impossible input | Not finite numbers, times not increasing, fewer than 2 points, a position over 10 km from the origin, a history longer than 30 s, a gap over 5 s | **422** with a message saying what is wrong (**413** for more than `MAX_PEOPLE`, 64, people) | `rejected_input` |
| 2. Out-of-range input | Speed over the last 1 s above 3 m/s (training pedestrians walk about 0–2.5 m/s), or a jump over 2 m within 0.5 s (often two tracks swapped) | **200**, answered by constant velocity: `source: "cv_guardrail"` plus a `warnings` list | `out_of_range_input` |
| 3. Check the model's output | LSTM output not finite, faster than 4 m/s between two points, or more than 6 m from constant velocity at 3.2 s | **200**, constant velocity instead: `source: "cv_guardrail"`, warning starts with "the LSTM" | `lstm_output_fallback` |
| 4. Rate limit | More than `RATE_LIMIT` (60) requests per second from one client on `/predict` or `/detect` (bursts up to twice that) | **429** with `Retry-After` | `rate_limited` |
| – Picture size | `/detect` picture over `MAX_IMAGE_MB` (8 MB) or a side over 4096 px | **413** | `picture_too_large` |

Why layer 2 answers instead of refusing: the car still needs a prediction for a fast or jumping track, and constant velocity is the safe, honest answer there (on the v6 evaluation it was as safe as the LSTM). The LSTM is only trusted inside the range it was trained on.
How often layer 2 would fire on the car's own camera tracks (60 runs, 15,325 person-moments): 1.3% for speed, 4.0% for jumps.
The thresholds are constants at the top of `service/predictor.py`; `RATE_LIMIT=0` turns the rate limit off.
A rising `out_of_range_input` or `lstm_output_fallback` share raises the `GuardrailSpike` alert (over 20% of people for 10 minutes).

## Metrics, and why each one is there

| Metric | Type | Why |
|---|---|---|
| `syc_request_seconds{endpoint}` | histogram | Latency p50 / p95 / p99. The car plans every 100 ms, so `/predict` must stay well below that (alert above 100 ms p95). |
| `syc_model_seconds{model}` | histogram | Time inside the ONNX network only. It separates model cost from request overhead. |
| `syc_requests_total{endpoint,status}` | counter | Throughput and error rate (alert above 1% errors). |
| `syc_predictions_total{source}` | counter | How often each path answers. A rising `cv_fallback` share means tracks are breaking up (alert above 50%). The `motion_gate` share shows how many people stand still. |
| `syc_people_per_request` | histogram | Batch size, which drives latency. |
| `syc_wobbling_total` | counter | How often people hesitate. |
| `syc_prediction_speed_mps` | histogram | Drift monitor: the predicted walking speed shifts when the input data changes. |
| `syc_detections_per_image`, `syc_detection_confidence` | histogram | Camera drift monitor: falling YOLO confidence means the pictures no longer look like the training pictures. |
| `syc_guardrail_total{kind}` | counter | Guardrail actions (see Guardrails). |
| `syc_model_info` | info | Model file names and hashes, so every number can be traced to an exact model. |
| `process_*` (built in) | gauge | Memory and CPU of the service. |

Alert rules are in `deploy/alerts.yml`. The Grafana dashboard is in `deploy/grafana/dashboards/see_you_coming.json` and loads automatically.

## Files

```
service/predictor.py      the models: LSTM v3 / constant velocity / motion gate / wobble flag, YOLO detector
service/app.py            FastAPI app and Prometheus metrics
service/test_service.py   end-to-end checks (pytest, no server needed)
service/load_test.py      traffic generator with latency report (standard library only)
service/Dockerfile        image: python 3.11 slim + ONNX Runtime, runs as a normal user, health check
.dockerignore             the image gets only service/, yolo_onnx.py and the 3 model files
deploy/                   docker-compose with Prometheus (alerts) and Grafana (dashboard)
```
