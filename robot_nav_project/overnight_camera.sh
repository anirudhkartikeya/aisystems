#!/bin/zsh
# overnight_camera.sh - the camera-error experiments (Dec 2026), on the same 100 training scenes with the car's own camera.
#   zsh overnight_camera.sh            (about 4 hours; safe to stop and restart: finished runs are skipped)
# 1 today's car  2 + better tracker  3 + roadside sensors at crossings  4 + wide-angle camera (80 deg tall, ~96 deg across)
cd "$(dirname "$0")"
S=(5000-5099)
W=12
caffeinate -i python record_runs.py --tag cam_base  --seeds $S --brains lstm --modes feet --workers $W
caffeinate -i python record_runs.py --tag cam_trk   --seeds $S --brains lstm --modes feet --workers $W --set TRACK_SECOND_PASS=True TRACK_MERGE_DUPLICATES=True
caffeinate -i python record_runs.py --tag cam_infra --seeds $S --brains lstm --modes feet --workers $W --set INFRA_SENSORS=True
caffeinate -i python record_runs.py --tag cam_wide  --seeds $S --brains lstm --modes feet --workers $W --set CAMERA_FOV=80.0
echo "ALL FOUR DONE"
