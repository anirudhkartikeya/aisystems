#!/bin/zsh
# overnight_lidar.sh - seeing the people the camera can't (Dec 3 2026), same 100 training scenes as overnight_camera.sh
#   zsh overnight_lidar.sh      (about 3.5 hours; safe to stop and restart: finished runs are skipped)
# 0 quick smoke test (2 drives, everything on) - stops here if it crashes
# 1 + 360-degree lidar   2 + lidar and blind-spot watch   3 + blind-spot watch only
cd "$(dirname "$0")"
S=(5000-5099)
W=12
caffeinate -i python record_runs.py --tag lidar_smoke --seeds 5000-5001 --brains lstm --modes feet --workers 2 \
  --set LIDAR_360=True BLIND_SPOT_WATCH=True || { echo "SMOKE TEST FAILED - stopping"; exit 1; }
echo "smoke test ok"
caffeinate -i python record_runs.py --tag cam_lidar       --seeds $S --brains lstm --modes feet --workers $W --set LIDAR_360=True
caffeinate -i python record_runs.py --tag cam_lidar_blind --seeds $S --brains lstm --modes feet --workers $W --set LIDAR_360=True BLIND_SPOT_WATCH=True
caffeinate -i python record_runs.py --tag cam_blind       --seeds $S --brains lstm --modes feet --workers $W --set BLIND_SPOT_WATCH=True
echo "ALL THREE DONE"
