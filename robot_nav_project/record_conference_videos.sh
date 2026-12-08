#!/bin/bash
# Records the new conference demo videos (about 30-60 min, 4 at a time). Run from the project folder:
#   bash record_conference_videos.sh
# Videos go to demo_videos/. Logs go to demo_videos/logs/.
cd "$(dirname "$0")"
mkdir -p demo_videos/logs
jobs=(
  # 1. Fast car, 4 m/s: reactive vs LSTM (simulator positions)
  "--seed 3057 --brain reactive --lighting morning --set CAR_MAX_SPEED=4.0 ROBOT_MAX_SPEED=4.0 --tag fast_4ms"
  "--seed 3057 --brain lstm     --lighting morning --set CAR_MAX_SPEED=4.0 ROBOT_MAX_SPEED=4.0 --tag fast_4ms"
  # 2. A busy scene at normal speed: reactive vs LSTM
  "--seed 3128 --brain reactive --lighting overcast --tag busy_street"
  "--seed 3128 --brain lstm     --lighting overcast --tag busy_street"
  # 3. Car's own camera: one front camera vs + roadside sensors vs wide lens (same scene)
  "--seed 5063 --brain lstm --lighting noon --perception yolo --tag one_camera"
  "--seed 5063 --brain lstm --lighting noon --perception yolo --set INFRA_SENSORS=True ZEBRA_STILL_CLEAR=True --tag roadside_sensors"
  "--seed 5063 --brain lstm --lighting noon --perception yolo --set CAMERA_FOV=80.0 --tag wide_lens"
  # 4. Evening light, car's own camera
  "--seed 12 --brain lstm --lighting evening --perception yolo --tag evening_camera"
)
i=0
for j in "${jobs[@]}"; do
  i=$((i+1))
  echo "start $i: $j"
  python record_demo.py $j > demo_videos/logs/job$i.txt 2>&1 &
  while [ "$(jobs -r | wc -l)" -ge 4 ]; do sleep 5; done
done
wait
echo "=== all done ==="
grep -h "^done:" demo_videos/logs/job*.txt
