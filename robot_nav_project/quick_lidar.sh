#!/bin/zsh
# quick_lidar.sh - a quick look (3 scenes) at the 360-degree lidar and the blind-spot watch, about 10 minutes.
# Compared with today's car (run_data/cam_base) on the same scenes. For the full test: zsh overnight_lidar.sh
cd "$(dirname "$0")"
caffeinate -i python record_runs.py --tag quick_lidar       --seeds 5002 5063 5010 --brains lstm --modes feet --workers 3 --set LIDAR_360=True
caffeinate -i python record_runs.py --tag quick_lidar_blind --seeds 5002 5063 5010 --brains lstm --modes feet --workers 3 --set LIDAR_360=True BLIND_SPOT_WATCH=True
echo "QUICK TEST DONE"
