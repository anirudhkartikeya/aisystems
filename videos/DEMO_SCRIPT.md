# Demo screencast script (5:30)

The video is recorded automatically by `videos/record_screencast.sh` (screen only). Every section starts at a fixed
time, so you can record your voice afterwards by following the clock below. Commands assume the repository is at
`~/Documents/aisystems`.

## How to record

```
open -a Docker                      # wait ~30 s until Docker is running
cd ~/Documents/aisystems
conda activate aml
bash videos/record_screencast.sh
```
1. Setup (not recorded): it builds and starts the containers and opens a separate Chrome window (a demo profile).
   Log in to Grafana there once (local default login, "Skip" the new-password screen), then press Enter.
2. Quit other apps, turn on Do Not Disturb, press Enter, and don't touch the mouse or keyboard for 5:30.
3. The result is `videos/screencast_raw.mov`. All browser pages and the driving clips play **full screen**.

## 0:00 – 0:15  Introduction (title card)

> "This is See You Coming, a simulated self-driving car that predicts where pedestrians will walk. I'll start the
> deployed system, use it, show it driving, show the backend and the monitoring, and then break it."

## 0:15 – 0:50  Start it up

`docker compose up -d`, `docker compose ps`, `curl localhost:8000/health`
> "Three containers: the prediction API, Prometheus and Grafana. The health endpoint shows both ONNX models loaded,
> with their SHA-256 hashes, so I know exactly which model version is serving."

## 0:50 – 1:35  Use it

Two `/predict` calls, then traffic starts in the background and the API docs open full screen.
> "A pedestrian walking at 1.3 metres per second: the LSTM answers with eight future positions over 3.2 seconds.
> A person standing still: the motion gate answers 'stays put', so the car doesn't wait for a drift that isn't there.
> These are the endpoints: predict, detect, health, info and metrics."

## 1:35 – 3:00  The car driving (full screen, x2 speed)

Clips recorded by the simulator (`python main.py video`), the same pace as the conference demo:
1. **Reactive vs LSTM, same scene** (27 s)
   > "Same scene, same people, same moment. Left, the car that only reacts hits the pedestrian. Right, the car with
   > prediction sees where she is going — orange — and swerves along the green path."
2. **Night, camera + YOLO only** (20 s)
   > "Here the car sees the world only through its camera and our fine-tuned YOLO detector, at night."
3. **4 m/s, reactive vs LSTM** (17 s)
   > "At double speed the reactive car gets much worse — 72% of drives touch someone — while prediction stays near 1%."
4. **Front camera vs 360° lidar** (12 s)
   > "Most remaining error is people the camera can't see. A 360-degree lidar halved the prediction error in our test."

## 3:00 – 3:25  The backend

`docker compose logs api`, `curl /metrics | grep syc_`
> "Every request is logged, and every answer is counted by which path produced it: LSTM, motion gate or fallback."

## 3:25 – 4:15  Monitoring (full screen)

Prometheus targets → Prometheus alerts → Grafana dashboard.
> "Prometheus scrapes the API every five seconds; the target is UP, and these are the five alert rules. In Grafana,
> latency stays around 5 milliseconds at the 95th percentile, far under the car's 100-millisecond cycle. This panel
> shows which path answered; if the fallback share or guardrail actions jumped, an alert would fire."

## 4:15 – 5:22  Break it

> "A track with a 10-second gap is refused with HTTP 422 and a plain reason. Someone 'walking' at 10 metres per second
> is outside the training range, so the API answers with a straight-line fallback and a warning. A flood of 400
> requests gets HTTP 429 from the rate limit. Now I stop the API: health fails, and Prometheus marks the target DOWN.
> I start it again and it is healthy within seconds."

## 5:22 – 5:30  Wrap up (closing card)

> "Prediction cut drives that touched a person from 52% to 2%. The models run in ONNX, fit edge devices in 8-bit,
> and the service is guarded and monitored. Code, report and results are in the repository."

## After recording

1. Watch it once; check nothing private is visible.
2. Add your voice (iMovie: drag the video in, record voice-over following the times above).
3. Upload to YouTube as **Unlisted**, put the link in `videos/README.md` and section 4 of the main README, then push.
