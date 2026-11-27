# contacts split by whether the car had been STANDING STILL (<= 0.1 m/s for the whole second before) when someone touched it
import gzip, csv, glob, json, sys, collections
for tag in sys.argv[1:]:
    res = collections.defaultdict(lambda: [0, 0, 0, []])       # runs, runs with any contact, runs with a moving contact
    for f in sorted(glob.glob(f"{tag}/rec/feet_*_steps.csv.gz")):
        import re
        m_ = re.search(r"feet_(\w+?)_s(\d+)_steps", f); brain, seed = m_.group(1), int(m_.group(2))
        touching, any_c, moving_c = False, False, False
        recent = collections.deque(maxlen=11)                  # speeds over the last 1 s (0.1 s steps)
        for r in csv.DictReader(gzip.open(f, "rt")):
            recent.append(float(r["speed"]))
            g = r["min_gap"]
            neg = g not in ("", "inf") and float(g) < 0
            if neg and not touching:
                any_c = True
                if max(recent) > 0.1:
                    moving_c = True
            touching = neg
        x = res[brain]; x[0] += 1; x[1] += any_c; x[2] += moving_c
        if any_c: x[3].append((seed, "MOVING" if moving_c else "stopped"))
    for b, (n, a, m, lst) in res.items():
        print(f"{tag:10s} {b:10s} runs {n:3d} | touching {a:2d} | car moving {m:2d} | car stopped {a - m:2d} | {lst}")
