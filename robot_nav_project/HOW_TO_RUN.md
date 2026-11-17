# Robot navigation simulator - how to run

Open a terminal in this folder and set up the environment once:
`conda env create -f environment.yml` (or `pip install -r requirements.txt`), then `conda activate aml`.
The project overview and results are in [README.md](README.md).

**Is everything working?** `python health_check.py` (about 1 minute): 34 checks - packages, models and
datasets are there, the building blocks, every brain drives and matches the saved stress tests, the old
results still reproduce, run_sim, both YOLO models, the dataset scripts. Report in `health_report.txt`.

## Watch it
- `python run_sim.py` : the town. The car drives east on the 4-lane main street in the right lane,
  moves ONCE into the left lane to get ready for the left turn, turns left at the T-junction on the green
  arrow, then stays in that lane up the loop road, round its curve and along the top road to the goal.
  5 people step out in front of it one after another:
  - P1: steps into the right half of the lane and stops. The car should swerve left.
  - P2: walks across. The car should swerve right, behind them.
  - P3: crosses on a zebra crossing. The car should stop.
  - P4: steps into the left half of the lane and stops. The car should swerve right.
  - P5: random side, contact point and behaviour each run. The brain decides.
  You set all of this in `config.py` under `TOWN_CROSSERS`: side, contact point on the car's front,
  stop or cross, and the expected action. After each run, `info["crossers"]` lists what the car was
  expected to do and what it actually did.
  - People only step off the curb while the car is driving towards them. If it is stopped (a light,
    a queue), they wait on the sidewalk.
  - The text above the car shows why it is going at that speed, in brackets: `[red light]`,
    `[car ahead]`, `[waiting for oncoming traffic to turn left]`, `[changing lane ...]`.
  - The lights are timed so the car gets green at both junctions. To practise red lights, change
    `TOWN_LIGHT_OFFSETS` in `config.py` (for example `[0.0, 20.0]`).
- `python run_sim.py --scenario random` : no scripted crossers, just city life and traffic
- `python run_sim.py --robot-off` : bird's-eye view of the whole town
- `python run_sim.py --layout street` : the old long street with 3 zebra crossings
- `python run_sim.py --lighting evening` : the other options are noon, morning, overcast and dusk
- `python run_sim.py --drive-through` : keep driving after a collision
- `python run_sim.py --speed 0.5` : slow motion
- Close the window (or press Ctrl+C in the terminal) to stop.

## The brains and the planner (who drives the car)
- `python run_sim.py` : the **predictive** brain drives (set the default with `BRAIN` in `config.py`)
- `python run_sim.py --brain reactive` : the **reactive** brain drives
- `python run_sim.py --brain lstm` : the **LSTM** brain drives (LSTM v3, `results/lstm_v3/`; set `LSTM_MODEL` in `config.py`)
- `python run_sim.py --brain none` : the old placeholder that ignores people (it hits them)

How it works, every 0.1 s:
1. **Perception** (`perception.py`): the car sees people only through its front camera
   (30 m, 90° wide, nobody hidden behind buildings, parked cars or other cars), plus
   close-range sensors (3 m all round). It senses other cars all round (40 m).
   Every person's track goes through a **Kalman filter** (`tracking.py`) that smooths jumpy camera
   positions and learns how noisy the camera is (exact positions: almost no smoothing).
   `TRACK_FILTER = "none"` in `config.py` switches it off.
2. **Brain** (`brains.py`): says where each seen person will be.
   - Reactive: where they are now.
   - Predictive: where they will be over the next 3 s, at their current walking velocity.
   - LSTM: the trained LSTM v3 predicts the next 3.2 s from 2.8 s of history plus context
     (curb, nearest crossing and its light, nearby cars and people). v3 was trained on noisy,
     Kalman-filtered tracks, like the car sees them (v2: perfect tracks only).
3. **Planner** (`planner.py`, the same for every brain): tries many candidate paths
   (stay, shift left or right, next lane, oncoming lane only if it is free) at several speeds, checks
   each one 4 s ahead against the people and the other cars, and drives the cheapest safe one.
   - It only leaves its lane for a person. Behind slow cars it just follows.
   - At a zebra crossing it always stops, never swerves.
   - It waits at red lights and before turning left without the green arrow.
   - If nothing is safe it brakes as hard as it can.
   - **Still-person guard:** someone standing still (< 0.3 m/s) may simply stay there, whatever the brain
     predicts, so the planner also keeps its gap from where they stand (`STILL_GUARD` in `config.py`).

What you see in the window:
- Blue lines: the camera's view.
- Green line: the chosen path.
- Orange lines above people's heads: where the brain thinks they will go.
- The text above the car: the brain and what it is doing, e.g. `[predictive: swerving left around a person]`.
- Turn the drawing off with `SHOW_PLAN = False` in `config.py`.

At the end of a run the terminal prints that run's metrics and, for P1-P5, what the
car was expected to do and what it did.

## Compare the brains (the project result)
- `python evaluate.py` : 50 runs with the reactive brain and the same 50 runs with the predictive brain
  (no window). It prints a table and saves `results/episodes.csv`, `results/people.csv` and `results/summary.csv`.
- `python evaluate.py --seeds 10` : a quicker check.
- `python evaluate.py --brains none reactive predictive` : also the old placeholder, as a baseline.
- `python evaluate.py --workers 8` : how many CPU cores to use (default: all but 2).

The metrics:
- **Safety**: runs hitting a person or a car, minimum gap to people, near misses (closer than 0.5 m),
  minimum time-to-collision.
- **Efficiency**: success rate (goal, no collision), time to goal, path length, time stopped.
- **Comfort**: hard brakes (stronger than 1.5 m/s²), strongest braking, steering jerk.
- **Decisions**: correct action for P1-P4, reaction gap (how far away the person was when the car first reacted).
- **Prediction**: ADE and FDE, the average and the final error (in metres) of the predictions over 3 s.

The planner's settings (margins, costs, how far ahead it looks) are all in `config.py` under
"Perception", "Brains" and "Planner".

## Realistic models (Blender)
The `models` folder already holds the 3D models: people, cars, a bus, trees, lamps,
traffic lights, benches, bus stops and a fountain. Buildings get real windows and shop
fronts automatically. To have Blender polish them, with smoothing and rounded edges:
1. Open Blender and click the **Scripting** tab at the top.
2. Click **Open**, choose `make_models.py` in this folder, then click **Run Script** (▶).
3. After a minute the models in `models/` are replaced by the smoothed ones. Blender also
   shows all the models side by side, and saves them as `models/robot_nav_models.blend`.
4. Run the simulator as usual.

- To go back to the simple shapes: set `USE_BLENDER_MODELS = False` in `config.py`.
- If the window is slow: set `GUI_SHADOWS = False` in `config.py`.
- Camera: `CAMERA_VIEW = "chase"` (behind the car, turning with it) or `"side"`. `CAMERA_SMOOTH` sets how
  gently it follows (bigger = smoother), and `CAMERA_DISTANCE` / `CAMERA_PITCH` set where it sits.
- Plain-coloured ground instead of the asphalt, slab and grass textures: set `TEXTURED_GROUND = False`.
- To edit a model by hand: change it in Blender, set `REBUILD = False` at the top of
  `make_models.py`, and run it again. Only the export runs, so your edits are kept.

## Make the datasets
Both scripts run without a window. Whole runs (seeds) go into one split - train / val / test =
14 / 3 / 3 out of every 20 seeds - so nothing from a test run leaks into training.

**LSTM data** (pedestrian positions every 0.4 s):
- `python make_data.py --episodes 3` : a quick test first.
- `python make_data.py --episodes 500` : the full set (60 s per run, town and street).
- Faster: open 4 terminals and give each its own range:
  `python make_data.py --start 0 --episodes 125`, `--start 125 --episodes 125`,
  `--start 250 --episodes 125`, `--start 375 --episodes 125`.
- Output in `trajectories/`: `peds_*.csv` (every person, every 0.4 s: x, y, velocity, what they are
  doing, on the road or not), `vehicles_*.csv` (every car; the robot car is kind "robot") and
  `episodes_*.csv` (one line per run).
- In about 3 of every 10 runs the robot car drives with the predictive brain, so people react to it.

**YOLO data** (camera pictures with exact labels):
- `python make_yolo_data.py --episodes 3` : a quick test first.
- `python make_yolo_data.py --episodes 80` : the full set, about 2,800 pictures.
- Faster: 4 terminals with `--start 0 --episodes 20`, `--start 20 --episodes 20`, and so on.
- Output in `dataset/`: `images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`
  (ready for `yolo train data=dataset/data.yaml`) and `index_*.csv`.
- Different lighting, crowds, traffic and camera angles in every run. Every 4th run the camera is
  on the robot car while the predictive brain drives; otherwise it rides on traffic cars all over town.

## Run dataset, checks and trustworthiness
- `python make_run_dataset.py --brains reactive predictive lstm --tag v3 --eval-start 2000 --eval-count 20` :
  every brain drives the same seeds (dev 0-19, eval 2000-2019). Per-step logs, `split.csv` (written before
  any run) and `manifest.json` (command, code version, config, versions, SHA-256 of every file) go to `run_data/v3/`.
- `python check_run_dataset.py run_data/v3` : 19 checks (files match the manifest, near misses recomputed from the logs, ...).
- `python reproduce_run.py run_data/v3 lstm_s2009` : replays one saved run and checks it matches the log.
- `python analyze_runs.py run_data/v3` : 95% intervals, paired per-seed comparisons, group results
  (output in `run_data/v3/analysis/`; `python analyze_runs.py run_data/v3 analysis_exact` writes to another folder).
  Rates such as "runs touching a person" use the exact (Clopper-Pearson) interval: 0 of 20 runs is 0-16.8 %,
  never [0, 0]. Paired yes/no outcomes use Newcombe's interval and an exact McNemar test; an interval that
  includes 0 is reported as "no difference detected", not "the same". Eval seeds are shown first; dev and
  pooled dev+eval separately. `safety_statements.txt` has report-ready sentences (`stats.py` does the maths).
- `python stress_test.py` : the same eval seeds with perception faults (noise, missed detections, delay);
  output in `run_data/stress/`. `python stress_test.py --resummarize --out run_data/stress` rebuilds the summary of
  saved runs (no new runs; the old summary is kept as `*_before_exact_ci.*`). The "YOLO-like mix" is a guessed
  fault model, not yet measured from YOLO in the driving loop.
- `python explain_lstm.py` : LSTM input importance; output in `results/lstm_v2/explain/`.
- `python explain_yolo_lime.py` : LIME on YOLO detections; output in `runs/yolo11n_sim_960/lime/`.
- `python stress_test.py --split dev --set TRACK_FILTER=none --out run_data/stress_dev_raw` : `--set` changes any
  `config.py` setting for every run (here: no Kalman filter), to compare versions on the same scenes.
- `python diagnose_contacts.py --brain lstm --condition "noise 0.1 m"` : for every contact: who, what they were
  doing and what the car was doing (driving into them, or stopped and they walked into it).

## Brain pages (one results page per brain)
- Every `python run_sim.py --brain ...` run rebuilds `run_reports/lstm.html`, `predictive.html` and `reactive.html`
  and opens the page of the brain that drove. Each page: the latest run (all metrics explained, P1-P5, chart),
  your runs averaged next to the other two brains, the newest stress test with that brain, the newest held-out
  test (`run_data/v*/`), and every run linked to its detailed report.
- `python brain_pages.py --open lstm` : rebuild the pages without driving (and open the LSTM one).

## Fresh-seed evaluation (frozen configuration)
1. Finish every driving change first. Then freeze:
   `python freeze.py --tag v4 --eval-start 3000 --eval-count 200` - saves `frozen/freeze_v4.json` (hash of every
   driving file, the full config, the LSTM model hash, the seed block; refuses seeds that were ever run).
2. `python make_run_dataset.py --brains reactive predictive lstm --tag v4 --eval-start 3000 --eval-count 200`
3. `python freeze.py --check v4` - must say `RESULT: OK` (nothing that drives the car changed after the freeze).
4. `python analyze_runs.py run_data/v4` and
   `python stress_test.py --dataset run_data/v4 --split eval --conditions clean "noise 0.1 m" "noise 0.3 m" "YOLO-like mix" --out run_data/stress_v4`
   200 seeds: if no run touches a person, the exact upper bound is about 1.8 % (20 seeds: 16.8 %).
   The seeds 3000-3199 are looked at once; changing the car afterwards means a new freeze and a new block.

## ONNX export (the models the API, Docker image and Hugging Face demo use)
1. Once, in the aml environment: `pip install onnx onnxruntime onnxscript onnxslim`
2. `python export_onnx.py` (5-10 minutes) - writes `results/onnx/`:
   `lstm_v3.onnx` + `lstm_v3.json` (the settings the brain needs with it), `yolo11n_sim_960_night.onnx`,
   and `export_report.txt`, which proves the ONNX models give the same answers:
   - LSTM: the same predictions as PyTorch on every input the brain gets during a real drive,
     and 20 dev seeds driven with `LSTM_BACKEND = "torch"` and `"onnx"` give the same runs
   - YOLO: the .onnx (run with ONNX Runtime only, `yolo_onnx.py` - no PyTorch, no ultralytics)
     finds the same people as the .pt on day and night validation pictures, whole and sliced
3. Use them: `LSTM_BACKEND = "onnx"` in config.py (or `--set LSTM_BACKEND=onnx` in stress_test.py);
   `detect.load_model("results/onnx/yolo11n_sim_960_night.onnx")`. `python health_check.py` checks both (part 8).
4. `python freeze.py --check v4` still certifies the v4 evaluation and lists what changed after it.

## Train the models
- `python train_lstm.py` : LSTM v2 on `trajectories/` (output in `results/lstm_v2/`).
- `python train_lstm.py --noisy` : **LSTM v3** (the default model): the same data, but each training track is
  rebuilt the way the car sees it - camera noise (0-0.3 m) smoothed by the car's Kalman filter (`results/lstm_v3/`).
- `python train_yolo.py --imgsz 960 --name yolo11n_sim_960` : fine-tune YOLO11n on `dataset/`.
- `python analyze_yolo.py --model runs/yolo11n_sim_960/weights/best.pt --imgsz 960` : recall by group.

## YOLO at night, in shadows and for far-away people
- **Night / shadow / dark clothes pictures** (own folder, new seeds; about 4 s per episode):
  `python make_yolo_data.py --out dataset_night --start 1000 --episodes 60 --lightings night harsh_shadow dusk --weights 0.5 0.3 0.2 --dark-clothes 0.35`
  - night = moonlight + the car's headlights + pools of light under the street lamps (`camera.night_scene`)
  - a person only gets a label if a camera could see them (bright enough, or standing out from what is behind)
- **Fine-tune on day + night together** (`dataset_mix.yaml`), starting from the day model:
  `python train_yolo.py --data dataset_mix.yaml --model runs/yolo11n_sim_960/weights/best.pt --imgsz 960 --epochs 30 --name yolo11n_sim_960_night`
- **Compare** on the same pictures: `python analyze_yolo.py --model <best.pt> --imgsz 960 --data dataset_night --tag _night`
- **Slicing (SAHI-style)** for far-away people: `detect.py` cuts the picture into overlapping tiles and merges the
  boxes. Off by default (`DETECT_SLICE` in `config.py`); measure it with `analyze_yolo.py ... --slice`.
  In Python: `from detect import load_model, detect; boxes, conf = detect(load_model(path), "picture.jpg", slice=True)`

## Where things are
| File | What it does |
|---|---|
| `config.py` | every number: sizes, speeds, crowd size, traffic, lights, lighting, camera |
| `roadmap.py` | the town and street maps: lanes, junctions, crossings, sidewalks, buildings |
| `world.py` | builds the scene and answers distance questions |
| `visuals.py` | how everything looks (people, cars, buildings, lights) |
| `pedestrians.py` | how people behave |
| `traffic.py` | how the other cars drive |
| `simulation.py` | runs everything step by step |
| `camera.py` | the car camera, YOLO labels, lighting, image variety |
| `perception.py` | what the car can see (front camera, close-range sensors, other cars) |
| `brains.py` | the reactive, constant-velocity (predictive) and LSTM brains |
| `lstm_features.py` | the context features the LSTM sees |
| `planner.py` | the shared planner and the Driver that connects perception, brain and planner |
| `metrics.py` | the numbers recorded for every run |
| `evaluate.py` | runs the reactive vs predictive comparison |
| `controllers.py` | the old placeholder driver |
| `model_specs.py` | the shapes of all 3D models (people, cars, street objects, buildings) |
| `make_models.py` | the Blender script that polishes and exports the models into `models/` |
| `make_data.py` | the LSTM dataset script |
| `make_yolo_data.py` | the YOLO dataset script |
| `train_lstm.py`, `train_yolo.py` | train the LSTM v2 and fine-tune YOLO11n |
| `analyze_yolo.py` | YOLO recall by group (size, lighting, crowd, camera) |
| `make_run_dataset.py` | the saved run dataset (per-step logs, split, manifest) |
| `check_run_dataset.py` | 19 automated checks on a run dataset |
| `reproduce_run.py` | replays one saved run and recomputes its near misses |
| `analyze_runs.py` | bootstrap CIs, paired comparisons, group results |
| `stress_test.py` | perception faults: position noise, missed detections, delay |
| `explain_lstm.py` | LSTM input importance (permutation + local explanations) |
| `explain_yolo_lime.py` | LIME explanations for YOLO detections |
| `tracking.py` | the Kalman filter for people's tracks (and the batch version used to train LSTM v3) |
| `detect.py` | run YOLO on one picture, optionally sliced (SAHI-style) |
| `diagnose_contacts.py` | who each contact was with and what the car was doing |
| `health_check.py` | checks that everything works (writes `health_report.txt`) |
| `run_report.py` | the per-run report saved by `run_sim.py` |

The version before the Blender models is the `robot_nav_update` folder.
