"""main.py - the single entry point of SEE YOU COMING.

Run every command from this folder (robot_nav_project/). Each sub-command starts one part of the system;
any extra arguments are passed on to the script behind it (add --help after a sub-command to see them).

    python main.py sim                       # watch the car drive the town (PyBullet window)
    python main.py sim --brain reactive      # the car without prediction
    python main.py sim --brain lstm --perception yolo --dataset-scene --seed 12   # camera + YOLO + LSTM
    python main.py replay --brain lstm       # record a drive, then replay it smoothly (best for demos)
    python main.py serve                     # the prediction API on http://localhost:8000 (docs at /docs)
    python main.py test                      # the API's automated tests (pytest)
    python main.py load --seconds 120        # send traffic to the running API (for the Grafana dashboard)
    python main.py health                    # the simulator's 43 health checks
    python main.py eval --tag v6             # a frozen evaluation (needs frozen/freeze_v6.json)
    python main.py video --brain lstm        # record a demo video without a window

For the containerised service with Prometheus and Grafana, see deploy/ (docker compose up --build).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

COMMANDS = {
    "sim":    ([sys.executable, "run_sim.py"], "watch the car drive (simulator window)"),
    "replay": ([sys.executable, "demo_replay.py"], "record a drive, then replay it smoothly"),
    "serve":  ([sys.executable, "-m", "uvicorn", "service.app:app", "--host", "127.0.0.1", "--port", "8000"],
               "the prediction API on http://localhost:8000"),
    "test":   ([sys.executable, "-m", "pytest", "-q", "service/test_service.py"], "the API's automated tests"),
    "load":   ([sys.executable, "service/load_test.py"], "send traffic to the running API"),
    "health": ([sys.executable, "health_check.py"], "the simulator's health checks"),
    "eval":   ([sys.executable, "run_eval.py"], "a frozen evaluation (reactive vs constant velocity vs LSTM)"),
    "video":  ([sys.executable, "record_demo.py"], "record a demo video (no window needed)"),
}


def usage():
    print(__doc__)
    print("Sub-commands:")
    for name, (_, text) in COMMANDS.items():
        print(f"  {name:7s} {text}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        usage()
        return 0
    name, rest = sys.argv[1], sys.argv[2:]
    if name not in COMMANDS:
        print(f"unknown sub-command '{name}'\n")
        usage()
        return 2
    cmd = COMMANDS[name][0] + rest
    print("running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=HERE)


if __name__ == "__main__":
    sys.exit(main())
