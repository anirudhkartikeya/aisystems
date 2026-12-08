"""demo_gui.py - run_sim.py with lighter window graphics, for a smoother live demo.

    python demo_gui.py --seed 12 --dataset-scene --brain lstm --no-report

Only the drawing changes (no shadows, the plan lines redrawn less often, real-time speed);
the car, the people and every decision are exactly the same as with run_sim.py.
"""
import config

config.GUI_SHADOWS = False        # shadows are the heaviest part of drawing the town
config.SHOW_PLAN_EVERY = 10       # predictions / chosen path redrawn once a second instead of twice
config.SIM_SPEED = 1.0            # real time (run_sim.py --speed still overrides)

import run_sim                    # noqa: E402

if __name__ == "__main__":
    run_sim.main()
