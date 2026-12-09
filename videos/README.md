# Videos

## Demo screencast (5:30, narrated)

**▶ Watch it here: [https://www.youtube.com/watch?v=W8RdyJ3Bw9c](https://www.youtube.com/watch?v=W8RdyJ3Bw9c)**

The screencast is hosted on YouTube (unlisted) because it is larger than GitHub's 100 MB file limit. It shows, in order: the containerised system starting
from a terminal, real prediction requests and their answers, the backend (logs and raw metrics), Prometheus and
Grafana picking up that traffic, and what happens with bad input, a request flood and a stopped service.
The script it follows is [DEMO_SCRIPT.md](DEMO_SCRIPT.md).

## Recording the screencast

`bash videos/record_screencast.sh` (from the repository folder, with the project environment active) records the whole
demo by itself in exactly 5:30 as `videos/screencast_raw.mov` (screen only): it starts the containers from the
terminal, sends real requests, plays the simulator drives full screen at 2x speed, shows the logs, then Prometheus
and Grafana full screen, and then breaks the system. Each section starts at a fixed time, so the narration can be
added afterwards following [DEMO_SCRIPT.md](DEMO_SCRIPT.md). The raw recording and the larger clips it plays
(`videos/screencast_clips/`) are not committed because of their size; the clips are regenerated with `python main.py video`.

## Short clips (in this folder)

| File | What it shows |
|---|---|
| [clip_side_by_side_reactive_vs_lstm.mp4](clip_side_by_side_reactive_vs_lstm.mp4) | The same scene and people: the reactive car (left) hits pedestrian P2; the LSTM car (right) predicts the crossing (orange) and swerves (green path). |
| [clip_fast_4ms_reactive_vs_lstm.mp4](clip_fast_4ms_reactive_vs_lstm.mp4) | The same comparison at 4 m/s. |

All clips are recorded headless from the simulator with `python main.py video` (`record_demo.py`), at 2× speed.
