"""brain_pages.py - one results page per brain: run_reports/lstm.html, predictive.html, reactive.html

    python brain_pages.py              # rebuild all three pages from what is saved
    python brain_pages.py --open lstm  # ... and open the LSTM page

run_sim.py rebuilds the pages after every run and opens the page of the brain that just drove.
Each page shows, for its brain:
  1. Latest run        result, all metrics (grouped and explained), the scripted people, the chart
  2. Your runs         averages over every run_sim.py run of this brain, next to the other two brains
  3. Stress test       the newest run_data/*/stress_runs.csv that includes this brain
  4. Held-out test     the newest run dataset (run_data/v*/runs.csv) on its eval seeds
  5. Every run         one row per run, newest first, linked to its detailed report.html
Rates of "runs touching a person" always carry an exact 95 % interval (stats.py): 0 of 20 runs is
shown as 0 % [0-16.8 %], never as a zero risk. Nothing here runs the simulator.
"""
import argparse
import csv
import datetime
import glob
import html
import json
import math
import os
import re
import webbrowser

import config
from metrics import action_text, is_correct
from stats import paired_rate_diff, rate_ci, verdict

BRAINS = ["lstm", "predictive", "reactive"]
NAMES = {"lstm": "LSTM brain", "predictive": "Constant-velocity brain", "reactive": "Reactive brain"}
ABOUT = {
    "lstm": "Predicts where each person will be over the next 3 s with a trained LSTM (v3: trained on noisy, "
            "Kalman-filtered tracks). It looks at the person's recent track plus the road, crossings, lights and "
            "nearby people and cars. This is the project's main brain.",
    "predictive": "Predicts that each person keeps walking at their current speed and direction for the next 3 s "
                  "(constant velocity). No training, no model file - the simple baseline the LSTM must beat.",
    "reactive": "No prediction: plans only around where people are right now. The baseline that shows what "
                "prediction adds.",
}
FOLDER = "run_reports"

# (key, label, explanation, group, better) - better: "low" / "high" / None
METRICS = [
    ("ped_collisions", "People touched", "times the car's body overlapped a person", "Safety", "low"),
    ("vehicle_collisions", "Cars touched", "times the car touched another car", "Safety", "low"),
    ("near_misses", "Near misses", f"a person came within {config.NEAR_MISS_DIST} m without touching", "Safety", "low"),
    ("min_gap", "Closest gap (m)", "smallest surface-to-surface distance to any person (negative = overlap)",
     "Safety", "high"),
    ("min_ttc", "Shortest time-to-collision (s)", "how soon the car would have reached someone at that moment's "
                                                  "closing speed (99 = never closing in)", "Safety", "high"),
    ("result", "How the run ended", "goal, collision or timeout (still driving at the time limit)", "Getting there", None),
    ("success", "Success", "reached the goal without touching anyone", "Getting there", "high"),
    ("time", "Time (s)", "time to the goal (or until the run ended)", "Getting there", "low"),
    ("path_length", "Path length (m)", "distance the car drove", "Getting there", None),
    ("time_stopped", "Time stopped (s)", "time standing still (below 0.1 m/s)", "Getting there", "low"),
    ("hard_brakes", "Hard brakes", f"times it braked harder than {config.HARD_BRAKE} m/s2", "Comfort", "low"),
    ("max_decel", "Strongest braking (m/s2)", "the hardest it braked", "Comfort", "low"),
    ("steer_jerk", "Steering jerk (rad/s2)", "how jerky the steering was (lower = smoother)", "Comfort", "low"),
    ("correct_actions", "Correct actions", "scripted people P1-P4 handled as planned (swerve or stop); P5 decides "
                                           "for itself and is not graded", "Decisions", "high"),
    ("reaction_gap", "Reaction distance (m)", "how far from a scripted person the car first reacted (bigger = earlier)",
     "Decisions", "high"),
    ("ade", "Prediction error ADE (m)", "average distance between predicted and real positions over 3 s "
                                        "(the reactive brain 'predicts' people stay put)", "Prediction", "low"),
    ("fde", "Prediction error FDE (m)", "the same, at the end of the 3 s", "Prediction", "low"),
]
LABEL = {k: lab for k, lab, *_ in METRICS}


# ------------------------------------------------------------------ reading saved runs
def _num(v):
    if isinstance(v, (int, float)):
        return v
    try:
        return int(v)
    except (TypeError, ValueError):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v


def _from_txt(folder):
    """older report folders have only report.txt: read the numbers back from it"""
    txt = open(os.path.join(folder, "report.txt")).read().splitlines()
    by_label = {lab: k for k, lab, *_ in METRICS}
    by_label.update({"Success": "success", "Correct actions": "correct_actions"})
    row, people = {}, []
    m = re.match(r"brain (\w+), layout (\w+), scenario (\w+), seed (-?\d+), lighting (\w+), made (.+)", txt[1])
    if not m:
        return None
    brain, layout, scenario, seed, lighting, made = m.groups()
    for line in txt[3:]:
        label = line[:32].strip()
        if label in by_label:
            val = line[33:43].strip()
            k = by_label[label]
            if k == "success":
                row[k] = int(val == "yes")
            elif k == "correct_actions":
                a, b = val.split("/")
                row[k], row["graded_people"] = int(a), int(b)
            else:
                row[k] = _num(val)
        pm = re.match(r"\s+(OK|NO|--) (P\d): expected (\S+)\s+did (\S+)\s+closest (-?[\d.]+) m\s+\((\w+), from the (\w+), "
                      r"(on a zebra|not on a crossing)", line)
        if pm:
            people.append({"name": pm[2], "expected": pm[3], "action": pm[4], "min_gap": float(pm[5]),
                           "behaviour": pm[6], "side": pm[7], "zebra": pm[8] == "on a zebra"})
    return {"brain": brain, "layout": layout, "scenario": scenario, "seed": int(seed), "lighting": lighting,
            "made": made, "row": row, "people": people, "settings": {}}


def load_runs(folder=FOLDER):
    runs = []
    for d in sorted(glob.glob(os.path.join(folder, "*_seed*_*"))):
        if not os.path.isdir(d):
            continue
        try:
            if os.path.exists(os.path.join(d, "run.json")):
                r = json.load(open(os.path.join(d, "run.json")))
            elif os.path.exists(os.path.join(d, "report.txt")):
                r = _from_txt(d)
            else:
                r = None
        except Exception as e:                       # a damaged folder must not break the pages
            print(f"(skipped {d}: {e})")
            r = None
        if r and r.get("brain") in BRAINS:
            r["folder"] = os.path.basename(d)
            r["row"] = {k: _num(v) for k, v in r["row"].items()}
            runs.append(r)
    runs.sort(key=lambda r: r["made"])
    return runs


def _latest(pattern, brain):
    """newest stress folder (by its runs file) that includes this brain"""
    best = None
    for path in glob.glob(pattern):
        try:
            with open(path) as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if any(r.get("brain") == brain for r in rows):
            t = os.path.getmtime(path)
            if best is None or t > best[0]:
                best = (t, path, rows)
    return best


# ------------------------------------------------------------------ small helpers
e = html.escape


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def rate_cell(k, n):
    if n == 0:
        return "-"
    p, lo, hi = rate_ci(k, n)
    return f"{k} of {n} &nbsp;<b>{100 * p:.0f} %</b> <span class=ci>[{100 * lo:.1f}-{100 * hi:.1f}]</span>"


def mean_of(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and not
            (isinstance(r.get(key), float) and math.isnan(r[key]))]
    return sum(vals) / len(vals) if vals else None


def table(head, body, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    return f"<div class=scroll><table class='{cls}'><tr>{h}</tr>{''.join(body)}</table></div>"


def nav(brain):
    links = " ".join(f"<a class='{'on' if b == brain else ''}' href='{b}.html'>{e(NAMES[b])}</a>" for b in BRAINS)
    return f"<nav>{links}</nav>"


def value_text(row, key):
    v = row.get(key)
    if key == "success":
        return "yes" if v else "no"
    if key == "correct_actions":
        return f"{v} / {row.get('graded_people', 4)}"
    return fmt(v, 3 if key in ("min_gap", "steer_jerk", "ade", "fde") else 2)


# ------------------------------------------------------------------ the sections
def section_latest(run):
    if run is None:
        return ("<h2>1. Latest run</h2><p class=muted>No run of this brain yet. Run "
                "<code>python run_sim.py --brain ...</code> and this page fills in.</p>")
    row = run["row"]
    good = bool(row.get("success"))
    tiles = [("People touched", row.get("ped_collisions")), ("Closest gap", f"{fmt(row.get('min_gap'))} m"),
             ("Near misses", row.get("near_misses")), ("Reached goal", "yes" if row.get("result") == "goal" else "no"),
             ("Correct actions", value_text(row, "correct_actions")), ("Time", f"{fmt(row.get('time'), 1)} s")]
    tiles_html = "".join(f"<div class=tile><div class=tl>{e(a)}</div><div class=tv>{e(str(b))}</div></div>"
                         for a, b in tiles)
    groups, body = [], []
    for k, lab, text, grp, _ in METRICS:
        if k not in row:
            continue
        if grp not in groups:
            groups.append(grp)
            body.append(f"<tr class=grp><td colspan=3>{e(grp)}</td></tr>")
        body.append(f"<tr><td>{e(lab)}</td><td class=v>{e(value_text(row, k))}</td><td class=x>{e(text)}</td></tr>")
    prow = []
    for p_ in run.get("people", []):
        ok = {True: "OK", False: "NO", None: "--"}[p_["correct"] if "correct" in p_ else is_correct(p_)]
        prow.append(f"<tr class={'ok' if ok == 'OK' else 'bad' if ok == 'NO' else ''}><td>{ok}</td><td>{e(p_['name'])}</td>"
                    f"<td>{e(str(p_['expected']))}</td><td>{e(action_text(p_))}</td><td class=v>{p_['min_gap']:.2f}</td>"
                    f"<td>{e(str(p_.get('behaviour', '')))}, from the {e(str(p_.get('side', '')))}</td></tr>")
    chart = ""
    if os.path.exists(os.path.join(FOLDER, run["folder"], "report.png")):
        chart = f"<h3>Speed and closest gap over the run</h3><img src='{e(run['folder'])}/report.png' alt='chart'>"
    sets = run.get("settings") or {}
    sets_txt = ", ".join(f"{k} {v}" for k, v in sets.items())
    return f"""<h2>1. Latest run</h2>
<p class=muted>seed {run['seed']}, {e(run['layout'])} / {e(run['scenario'])}, lighting {e(run['lighting'])},
made {e(run['made'])}{(' - ' + e(sets_txt)) if sets_txt else ''} &nbsp;
<a href='{e(run['folder'])}/report.html'>detailed report</a></p>
<p><span class='badge {'good' if good else 'bad'}'>{'SUCCESS' if good else 'NOT A SUCCESS'}</span>
&nbsp; ended with: <b>{e(str(row.get('result')))}</b></p>
<div class=tiles>{tiles_html}</div>
<h3>All metrics</h3>{table(['Metric', 'Value', 'What it means'], body)}
<h3>Scripted people</h3>
{table(['', 'Person', 'Planned', 'What the car did', 'Closest gap (m)', 'What they did'], prow)}
<p class=muted>OK = handled as planned without contact, NO = not, -- = P5 decides for itself (not graded).
Someone who walks across and has already left the car's path may be passed straight.</p>
{chart}"""


def section_yours(brain, runs):
    order = [brain] + [b for b in BRAINS if b != brain]
    by = {b: [r["row"] for r in runs if r["brain"] == b] for b in BRAINS}
    head = ["Metric"] + [f"{'<b>' if b == brain else ''}{e(NAMES[b])}{'</b>' if b == brain else ''}" for b in order]
    body = [f"<tr><td>Runs</td>{''.join(f'<td class=v>{len(by[b])}</td>' for b in order)}</tr>"]
    for lab, key in (("Runs touching a person", "ped_collisions"), ("Reached the goal", "result"), ("Success", "success")):
        cells = []
        for b in order:
            rows = by[b]
            if key == "ped_collisions":
                k = sum(1 for r in rows if (r.get(key) or 0) > 0)
            elif key == "result":
                k = sum(1 for r in rows if r.get(key) == "goal")
            else:
                k = sum(1 for r in rows if r.get(key))
            cells.append(f"<td>{rate_cell(k, len(rows))}</td>")
        body.append(f"<tr><td>{lab}</td>{''.join(cells)}</tr>")
    for key in ("min_gap", "near_misses", "time", "hard_brakes", "steer_jerk", "reaction_gap", "ade", "fde"):
        body.append(f"<tr><td>{e(LABEL[key])} <span class=muted>(average)</span></td>" +
                    "".join(f"<td class=v>{fmt(mean_of(by[b], key), 3 if key in ('steer_jerk', 'ade', 'fde') else 2)}</td>"
                            for b in order) + "</tr>")
    cells = []
    for b in order:
        got = sum(r.get("correct_actions", 0) for r in by[b])
        of = sum(r.get("graded_people", 4) for r in by[b] if "correct_actions" in r)
        cells.append(f"<td>{rate_cell(got, of) if of else '-'}</td>")
    body.append(f"<tr><td>Correct actions (P1-P4)</td>{''.join(cells)}</tr>")
    return f"""<h2>2. Your runs, averaged</h2>
<p class=muted>Every <code>run_sim.py</code> run of each brain so far. These are whatever seeds you picked, so the
brains may not have driven the same scenes, and a few runs say little - the stress test and the held-out test below
compare them on the same seeds. Intervals in [ ] are exact 95 % intervals.</p>
{table(head, body, 'cmp')}"""


def _stress_rows(rows, brain):
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    brains = [b for b in BRAINS if any(r["brain"] == b for r in rows)]
    brains = [brain] + [b for b in brains if b != brain]
    body = []
    for c in conds:
        for b in brains:
            rr = [r for r in rows if r["condition"] == c and r["brain"] == b]
            if not rr:
                continue
            k = sum(1 for r in rr if int(r["ped_collisions"]) > 0)
            g = sum(1 for r in rr if r["result"] == "goal")
            f = lambda key: sum(float(r[key]) for r in rr) / len(rr)
            fdes = [float(r["fde"]) for r in rr if r.get("fde") not in ("", "nan", None)]
            fdes = [x for x in fdes if not math.isnan(x)]
            mark = " class=me" if b == brain else ""
            body.append(f"<tr{mark}><td>{e(c)}</td><td>{e(NAMES[b])}</td><td>{rate_cell(k, len(rr))}</td>"
                        f"<td class=v>{100 * g / len(rr):.0f} %</td><td class=v>{f('min_gap'):.2f}</td>"
                        f"<td class=v>{f('near_misses'):.2f}</td><td class=v>{f('hard_brakes'):.2f}</td>"
                        f"<td class=v>{(sum(fdes) / len(fdes)) if fdes else float('nan'):.2f}</td></tr>")
    return body


def section_stress(brain):
    found = _latest(os.path.join("run_data", "*", "stress_runs.csv"), brain)
    if not found:
        return "<h2>3. Stress test</h2><p class=muted>No stress test with this brain yet (python stress_test.py).</p>"
    t, path, rows = found
    folder = os.path.dirname(path)
    meta = {}
    try:
        meta = json.load(open(os.path.join(folder, "stress.json")))
    except Exception:
        pass
    seeds = sorted({int(r["seed"]) for r in rows})
    when = datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
    sets = meta.get("settings") or {}
    note = (f"{e(folder)} - {len(seeds)} {e(str(meta.get('split', '?')))} seeds ({seeds[0]}-{seeds[-1]}), "
            f"tracking filter {e(str(meta.get('tracking_filter', '?')))}, saved {when}"
            + (f", settings {e(json.dumps(sets))}" if sets else ""))
    body = _stress_rows(rows, brain)
    return f"""<h2>3. Stress test (camera faults)</h2>
<p class=muted>{note}. The same seeds with worse "eyes": noisy, missed or late positions. The YOLO-like mix is a
<b>guessed</b> fault model (0.1 m noise, 20 % missed, 0.2 s delay), not yet measured from YOLO in the driving loop.</p>
{table(['Condition', 'Brain', 'Runs touching a person', 'Reached goal', 'Closest gap (m)', 'Near misses / run',
        'Hard brakes / run', 'Prediction FDE (m)'], body, 'cmp')}"""


def section_heldout(brain):
    best = None
    for path in glob.glob(os.path.join("run_data", "v*", "runs.csv")):
        t = os.path.getmtime(path)
        if best is None or t > best[0]:
            best = (t, path)
    if not best:
        return ""
    folder = os.path.dirname(best[1])
    with open(best[1]) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "eval"]
    if not any(r["brain"] == brain for r in rows):
        return ""
    man = {}
    try:
        man = json.load(open(os.path.join(folder, "manifest.json")))
    except Exception:
        pass
    seeds = sorted({int(r["seed"]) for r in rows})
    by = {b: {int(r["seed"]): r for r in rows if r["brain"] == b} for b in BRAINS}
    order = [brain] + [b for b in BRAINS if b != brain and by[b]]
    body = []
    for b in order:
        rr = list(by[b].values())
        k = sum(1 for r in rr if int(r["ped_collisions"]) > 0)
        g = sum(1 for r in rr if r["result"] == "goal")
        body.append(f"<tr{' class=me' if b == brain else ''}><td>{e(NAMES[b])}</td><td>{rate_cell(k, len(rr))}</td>"
                    f"<td>{rate_cell(g, len(rr))}</td>"
                    f"<td class=v>{sum(float(r['min_gap']) for r in rr) / len(rr):.2f}</td>"
                    f"<td class=v>{sum(float(r['near_misses']) for r in rr) / len(rr):.2f}</td></tr>")
    pairs = []
    for b in order[1:]:
        common = sorted(set(by[brain]) & set(by[b]))
        if not common:
            continue
        pr = paired_rate_diff([int(int(by[b][s]["ped_collisions"]) > 0) for s in common],
                              [int(int(by[brain][s]["ped_collisions"]) > 0) for s in common])
        pairs.append(f"<li>{e(NAMES[brain])} minus {e(NAMES[b])}, runs touching a person: "
                     f"<b>{100 * pr['diff']:+.1f}</b> points [{100 * pr['lo']:+.1f}, {100 * pr['hi']:+.1f}] over "
                     f"{len(common)} paired seeds ({pr['only_first'] + pr['only_second']} differ) - "
                     f"<b>{e(verdict(pr['lo'], pr['hi']))}</b></li>")
    models = ", ".join(os.path.basename(m) for m in (man.get("models") or {}))
    warn = ""
    if brain == "lstm" and man.get("models") and os.path.basename(config.LSTM_MODEL) not in models:
        warn = (f"<p class=warn>This test was made with an older LSTM model ({e(models)}) and older settings, not today's "
                f"{e(os.path.basename(config.LSTM_MODEL))}. It shows what was true then; the fresh-seed test replaces it.</p>")
    return f"""<h2>4. Held-out test</h2>{warn}
<p class=muted>{e(folder)}, eval seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds, never used for tuning), made
{e(str(man.get('created', '?')))}{(', LSTM model ' + e(models)) if models else ''}. Perfect simulator positions.</p>
{table(['Brain', 'Runs touching a person', 'Reached the goal', 'Closest gap (m)', 'Near misses / run'], body, 'cmp')}
<ul class=pairs>{''.join(pairs)}</ul>
<p class=muted>"No difference detected" means the interval includes 0 - it does not show the brains are equally
safe. Zero contacts in n runs is not a zero risk: see the interval.</p>"""


def section_all(brain, runs):
    mine = [r for r in runs if r["brain"] == brain][::-1]
    if not mine:
        return ""
    body = []
    for r in mine:
        row = r["row"]
        body.append(f"<tr><td><a href='{e(r['folder'])}/report.html'>{e(r['made'])}</a></td><td class=v>{r['seed']}</td>"
                    f"<td>{e(str(row.get('result')))}</td><td class=v>{row.get('ped_collisions', '-')}</td>"
                    f"<td class=v>{fmt(row.get('min_gap'))}</td><td class=v>{row.get('near_misses', '-')}</td>"
                    f"<td class=v>{value_text(row, 'correct_actions')}</td><td class=v>{fmt(row.get('time'), 1)}</td>"
                    f"<td class=v>{fmt(row.get('fde'))}</td></tr>")
    return f"""<h2>5. Every run of this brain</h2>
{table(['When', 'Seed', 'Ended', 'People touched', 'Closest gap (m)', 'Near misses', 'Correct', 'Time (s)', 'FDE (m)'], body)}"""


CSS = """
:root{--bg:#fafaf7;--fg:#1d2733;--muted:#5d6b7a;--line:#d9dee3;--card:#ffffff;--ok:#e3f4e8;--bad:#fbe4e1;--accent:#2471a3;--me:#eef5fb}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16191d;--fg:#e8ecf0;--muted:#9aa7b4;--line:#2c333b;--card:#1d2127;--ok:#183824;--bad:#3e1f1c;--accent:#6fb1e0;--me:#1b2a38}}
:root[data-theme="dark"]{--bg:#16191d;--fg:#e8ecf0;--muted:#9aa7b4;--line:#2c333b;--card:#1d2127;--ok:#183824;--bad:#3e1f1c;--accent:#6fb1e0;--me:#1b2a38}
*{box-sizing:border-box} body{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--fg);max-width:1080px;margin:0 auto;padding:16px}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px} nav a{padding:6px 12px;border:1px solid var(--line);border-radius:18px;color:var(--fg);text-decoration:none;background:var(--card)}
nav a.on{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
h1{font-size:24px;margin:0 0 6px} h2{font-size:19px;margin:34px 0 8px;padding-top:10px;border-top:1px solid var(--line)} h3{font-size:16px;margin:20px 0 8px}
a{color:var(--accent)} .muted{color:var(--muted)} code{font-size:13px;background:var(--card);border:1px solid var(--line);border-radius:4px;padding:1px 5px}
.badge{display:inline-block;padding:3px 12px;border-radius:12px;font-weight:700} .badge.good{background:var(--ok)} .badge.bad{background:var(--bad)}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin:14px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px} .tl{color:var(--muted);font-size:13px} .tv{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto} table{border-collapse:collapse;width:100%;min-width:560px} td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:14px} td.v{font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap} td.x{color:var(--muted)}
tr.grp td{font-weight:700;padding-top:14px;color:var(--accent)} tr.ok td:first-child{background:var(--ok)} tr.bad td:first-child{background:var(--bad)}
tr.me td{background:var(--me)} .ci{color:var(--muted);font-size:13px;white-space:nowrap} ul.pairs{padding-left:20px}
img{max-width:100%;border:1px solid var(--line);border-radius:6px}
.warn{background:var(--bad);border-radius:6px;padding:8px 12px}
"""


def build_page(brain, runs):
    mine = [r for r in runs if r["brain"] == brain]
    latest = mine[-1] if mine else None
    model = f" Model: <code>{e(config.LSTM_MODEL)}</code>." if brain == "lstm" else ""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    page = f"""<!doctype html><html lang=en><head><meta charset="utf-8">
<meta name=viewport content="width=device-width,initial-scale=1"><title>{e(NAMES[brain])} results</title>
<style>{CSS}</style></head><body>
{nav(brain)}
<h1>{e(NAMES[brain])}</h1>
<p>{e(ABOUT[brain])}{model}</p>
<p class=muted>SEE YOU COMING - simulated town, scripted people P1-P5. Page rebuilt {stamp}.</p>
{section_latest(latest)}
{section_yours(brain, runs)}
{section_stress(brain)}
{section_heldout(brain)}
{section_all(brain, runs)}
<p class=muted style="margin-top:30px">All numbers come from the simulator. Unless a stress condition says otherwise
the brains see perfect positions of people.</p>
</body></html>"""
    path = os.path.join(FOLDER, f"{brain}.html")
    with open(path, "w") as f:
        f.write(page)
    return path


def build_all(open_brain=None):
    os.makedirs(FOLDER, exist_ok=True)
    runs = load_runs()
    paths = {b: build_page(b, runs) for b in BRAINS}
    if open_brain in paths:
        webbrowser.open("file://" + os.path.abspath(paths[open_brain]))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", choices=BRAINS, default=None, help="open this brain's page afterwards")
    a = ap.parse_args()
    for b, pth in build_all(a.open).items():
        print(f"{b:10s} -> {pth}")
