#!/bin/bash
# record_screencast.sh - records the 5:30 demo screencast by itself (screen only, no sound; add your voice later).
#
#   cd ~/Documents/aisystems
#   conda activate aml
#   bash videos/record_screencast.sh
#
# Part 1 (setup, not recorded): builds and starts the containers, asks you to log in to Grafana once in a separate
# demo Chrome profile, prepares the full-screen clip player, then stops the containers.
# Part 2 (recorded, hands off, exactly 5:30): starts the system from the terminal, uses it, shows the car driving at
# the demo pace (x2 speed clips, full screen), the backend, Prometheus and Grafana full screen, then breaks it.
# Every section starts at a fixed time (see the timeline below and videos/DEMO_SCRIPT.md), so your voice-over can
# follow the clock. The video is saved as videos/screencast_raw.mov.
#
# macOS asks once for permission: System Settings > Privacy & Security > Screen Recording > allow your terminal
# app, then quit and reopen the terminal.
#
# Timeline:  0:00 title | 0:15 start | 0:50 use | 1:35 car (clips) | 3:00 backend | 3:25 monitoring
#            4:15 break it | 5:22 wrap-up card | 5:30 end
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
P="$ROOT/robot_nav_project"
OUT="$ROOT/videos/screencast_raw.mov"
CLIPS="$ROOT/videos/screencast_clips"
DUR=330                                             # 5:30 of recording
case "${TERM_PROGRAM:-}" in
  iTerm.app) TERMAPP="iTerm" ;;
  vscode) TERMAPP="Visual Studio Code" ;;
  *) TERMAPP="Terminal" ;;
esac
DASH="http://localhost:3000/d/see-you-coming?orgId=1&from=now-10m&to=now&refresh=5s&kiosk"
PLAYER="/tmp/syc_player.html"
CDIR="$HOME/.syc_demo_chrome"                       # separate Chrome profile just for the recording (keeps the Grafana login)
BROWSER="Google Chrome"
[ -d "/Applications/Google Chrome.app" ] || BROWSER=""

say_step() { printf "\n\033[1;36m━━━ %s ━━━\033[0m\n\n" "$1"; sleep 2; }
run() {                                             # type the command visibly, then run it
  printf "\033[1;32m\$ \033[0m"
  local i; for ((i = 0; i < ${#1}; i++)); do printf "%s" "${1:$i:1}"; sleep 0.025; done
  printf "\n"; sleep 0.4
  eval "$1"
  sleep "${2:-2}"
}
at() { while [ "$SECONDS" -lt "$1" ]; do sleep 0.2; done; }   # wait until this many seconds into the recording
back() { open -a "$TERMAPP"; sleep 0.8; }
chrome_gone() { local n=0; while pgrep -f "user-data-dir=$CDIR" >/dev/null && [ $n -lt 40 ]; do sleep 0.2; n=$((n + 1)); done; }
close_full() { pkill -f "user-data-dir=$CDIR" 2>/dev/null; chrome_gone; sleep 0.8; back; }
full() {                                            # show a page FULL SCREEN (Chrome kiosk mode) for N seconds
  if [ -n "$BROWSER" ]; then
    chrome_gone
    open -na "$BROWSER" --args --user-data-dir="$CDIR" --kiosk --no-first-run --no-default-browser-check \
      --hide-crash-restore-bubble --disable-features=Translate --autoplay-policy=no-user-gesture-required "$1"
    sleep "$2"
    close_full
  else open "$1"; sleep "$2"; back; fi
}
bigterm() {                                         # make the terminal fill the screen with a readable font
  [ "$TERMAPP" = "Terminal" ] || return 0
  osascript >/dev/null 2>&1 <<'OSA'
tell application "Finder" to set b to bounds of window of desktop
tell application "Terminal"
  activate
  set bounds of front window to {0, 30, item 3 of b, item 4 of b}
  set font size of current settings of front window to 17
end tell
OSA
}

# ------------------------------------------------------------------ part 1: setup (not recorded)
cd "$P/deploy" || { echo "run this from the aisystems folder: bash videos/record_screencast.sh"; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is not running: open -a Docker, wait 30 s, try again"; exit 1; }
[ -n "$BROWSER" ] || echo "NOTE: Google Chrome not found - pages will open in your default browser, not full screen."

# the driving clips (the demo videos, recorded by the simulator at x2 speed)
mkdir -p "$CLIPS"
for f in 1_side_by_side_reactive_vs_lstm.mp4 3_lstm_night_camera_yolo.mp4 5_fast_4ms_reactive_vs_lstm.mp4 12_camera_one_vs_lidar.mp4; do
  [ -f "$CLIPS/$f" ] || cp "$HOME/Downloads/SeeYouComing_demo_videos/$f" "$CLIPS/" 2>/dev/null \
    || { echo "missing clip $f (put it in $CLIPS)"; exit 1; }
done
python3 - "$CLIPS" "$PLAYER" <<'PY'
import json, sys, urllib.parse
clips, out = sys.argv[1], sys.argv[2]
# file, seconds to show (0 = whole clip), caption
L = [("1_side_by_side_reactive_vs_lstm.mp4", 0, "Same scene, same people: reactive (left) vs LSTM prediction (right)"),
     ("3_lstm_night_camera_yolo.mp4", 20, "At night, seeing only through its camera + YOLO"),
     ("5_fast_4ms_reactive_vs_lstm.mp4", 0, "Faster, 4 m/s: reactive vs LSTM"),
     ("12_camera_one_vs_lidar.mp4", 12, "Seeing more: front camera vs 360-degree lidar")]
items = [{"f": "file://" + urllib.parse.quote(f"{clips}/{f}"), "d": d, "t": t} for f, d, t in L]
html = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#000;overflow:hidden;cursor:none;font-family:-apple-system,Helvetica,Arial,sans-serif}
video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000}
#cap{position:absolute;top:14px;left:50%;transform:translateX(-50%);padding:8px 18px;border-radius:8px;
 background:rgba(0,0,0,.72);color:#fff;font-size:22px;font-weight:600;white-space:nowrap;transition:opacity .6s}
</style></head><body><video id="v" muted playsinline></video><div id="cap"></div><script>
const L=__L__;let i=0,t1,t2;const v=document.getElementById('v'),c=document.getElementById('cap');
function play(){if(i>=L.length){v.pause();return;}const it=L[i];c.textContent=it.t;c.style.opacity=1;
 v.src=it.f;v.play();clearTimeout(t1);clearTimeout(t2);t2=setTimeout(()=>c.style.opacity=0,6000);
 if(it.d)t1=setTimeout(next,it.d*1000);}
function next(){i++;play();}
v.addEventListener('ended',next);play();
</script></body></html>""".replace("__L__", json.dumps(items))
open(out, "w").write(html)
PY

echo "Setup: building and starting the containers ..."
docker compose build -q && docker compose up -d
until curl -sf localhost:8000/health >/dev/null; do sleep 1; done
until curl -sf localhost:3000/api/health >/dev/null; do sleep 1; done
if [ -n "$BROWSER" ]; then
  open -na "$BROWSER" --args --user-data-dir="$CDIR" --no-first-run --no-default-browser-check "http://localhost:3000/login"
  printf "\nA separate Chrome window opened (demo profile). Log in to Grafana there (local default login),\n"
  printf "click 'Skip' if it asks for a new password, then press Enter here: "; read -r _
  pkill -f "user-data-dir=$CDIR" 2>/dev/null; chrome_gone
fi
docker compose stop >/dev/null 2>&1
rm -f "$OUT"
cat <<'TXT'

Ready. Before you press Enter:
  - quit apps you don't want in the video (VS Code, mail, chat), close private browser tabs,
  - turn on Do Not Disturb (the terminal is enlarged automatically),
  - then do not touch the mouse or keyboard for 5 minutes 30 seconds.
TXT
printf "Press Enter to start recording: "; read -r _
cd "$ROOT"
bigterm
clear

# ------------------------------------------------------------------ part 2: the recording (5:30)
screencapture -v -V "$DUR" -C -x "$OUT" &
REC=$!
SECONDS=0
sleep 2
printf "\n\n   \033[1mSEE YOU COMING\033[0m\n   A self-driving car that predicts where pedestrians will walk\n\n   Demo: start it, use it, watch it drive, the backend, the metrics, and breaking it\n\n"

at 15; say_step "1. Start the system (API, Prometheus, Grafana)"
run "cd robot_nav_project/deploy" 1
run "docker compose up -d" 1
until curl -sf localhost:8000/health >/dev/null; do sleep 1; done
run "docker compose ps --format 'table {{.Service}}\t{{.Status}}\t{{.Ports}}'" 4
run "curl -s localhost:8000/health | python3 -m json.tool" 7

at 50; clear; say_step "2. Use it: predict where people will walk"
run "cd .." 1
run "H='Content-Type: application/json'" 1
run "curl -s localhost:8000/predict -H \"\$H\" -d @demo_requests/walking.json | python3 -m json.tool | head -32" 8
run "curl -s localhost:8000/predict -H \"\$H\" -d @demo_requests/standing.json | python3 -m json.tool | head -16" 6
run "python main.py load --seconds 230 --rate 5 >/dev/null 2>&1 &   # steady traffic for the dashboard" 1
full "http://localhost:8000/docs" 9

at 95; clear; say_step "3. The car driving with these predictions (simulator recordings, x2 speed)"
run "ls ../videos/screencast_clips" 2
full "file://$PLAYER" $((178 - SECONDS))

at 180; clear; say_step "4. The backend: service logs and raw metrics"
run "docker compose -f deploy/docker-compose.yml logs --tail 12 api" 6
run "curl -s localhost:8000/metrics | grep -E '^syc_(predictions|requests)_total'" 7

at 205; clear; say_step "5. Monitoring: Prometheus and Grafana"
full "http://localhost:9090/targets" 7
full "http://localhost:9090/alerts" 7
full "$DASH" 26

at 255; clear; say_step "6. Break it"
run "curl -s -w '\nHTTP %{http_code}\n' localhost:8000/predict -H \"\$H\" -d @demo_requests/gap.json" 4
run "curl -s localhost:8000/predict -H \"\$H\" -d @demo_requests/runner.json | python3 -m json.tool | grep -E 'source|warning'" 4
run "seq 1 400 | xargs -P 20 -I{} curl -s -o /dev/null -w '%{http_code}\n' -H \"\$H\" -d @demo_requests/walking.json localhost:8000/predict | sort | uniq -c" 4
run "docker compose -f deploy/docker-compose.yml stop api" 1
run "curl -s localhost:8000/health || echo 'service down'" 4
full "http://localhost:9090/targets" 7
run "docker compose -f deploy/docker-compose.yml start api" 1
until curl -sf localhost:8000/health >/dev/null; do sleep 1; done
run "curl -s localhost:8000/health | python3 -m json.tool | head -4" 3

at 322; clear
printf "\n\n   \033[1mSEE YOU COMING\033[0m\n\n"
printf "   Prediction: 52%% -> 2%% of drives touching a person (100 fresh scenes, p < 0.001)\n"
printf "   ONNX + 8-bit models, guarded FastAPI service, Prometheus + Grafana monitoring\n\n"
printf "   github.com/anirudhkartikeya/aisystems\n"

wait "$REC" 2>/dev/null
pkill -f "service/load_test.py" 2>/dev/null
( cd "$P/deploy" && docker compose stop >/dev/null 2>&1 )
printf "\n\nDone (%s s): %s\nAdd your voice, upload as Unlisted, and put the link in videos/README.md.\n" "$SECONDS" "$OUT"
