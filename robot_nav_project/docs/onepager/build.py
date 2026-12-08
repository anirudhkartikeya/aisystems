"""Builds the one-page summary: onepager.html -> SeeYouComing_OnePager.pdf (US Letter, colour)."""
import asyncio
import sys

sys.path.insert(0, ".")
import qr

REPO = "https://github.com/anirudhkartikeya/aisystems/tree/main/robot_nav_project"
qr_svg, qr_v, _ = qr.svg(REPO, scale=6, quiet=3)
DEMO = "https://huggingface.co/spaces/anirudh98492/see-you-coming-demo"
qr_demo, qd_v, _ = qr.svg(DEMO, scale=6, quiet=3)

INK, MUTED, LINE = "#1d1d1b", "#5f5e58", "#d9d6cc"
GREEN, BLUE, WARM = "#1f7a52", "#2c63b0", "#b8461a"
GREEN_BG, BLUE_BG, WARM_BG, GREY_BG = "#e6f3ec", "#e8eff9", "#f8ebe3", "#f3f2ee"


def box(x, y, w, h, title, sub, fill, stroke, bold=False):
    t = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
    cy = y + h / 2 - (6 if sub else 0) + 4
    t += f'<text x="{x + w / 2}" y="{cy}" text-anchor="middle" class="bt">{title}</text>'
    if sub:
        t += f'<text x="{x + w / 2}" y="{cy + 14}" text-anchor="middle" class="bs">{sub}</text>'
    return t


def arrow(x1, y1, x2, y2, color=INK, dash=False):
    d = ' stroke-dasharray="4 3"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.5"{d} '
            f'marker-end="url(#ah{color[1:]})"/>')


def diagram():
    W, H = 740, 248
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">',
         "<defs>" + "".join(
             f'<marker id="ah{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
             f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in (INK, GREEN, BLUE, WARM)) + "</defs>",
         f'<style>.bt{{font:600 11.5px Inter,system-ui,sans-serif;fill:{INK}}} .bs{{font:10px Inter,system-ui,sans-serif;fill:{MUTED}}}'
         f' .lane{{font:700 9.5px Inter,system-ui,sans-serif;fill:{MUTED};letter-spacing:.06em}} .al{{font:9.5px Inter,system-ui,sans-serif;fill:{MUTED}}}</style>']
    # lane 1: the car's driving loop (every 0.1 s)
    s.append(f'<text x="2" y="11" class="lane">THE CAR, EVERY 0.1 s (SIMULATION, ON THE LAPTOP)</text>')
    y, h = 20, 50
    xs = [2, 128, 254, 394, 548]
    s.append(box(xs[0], y, 112, h, "PyBullet town", "seeded scenes, traffic", GREY_BG, "#a9a69b"))
    s.append(box(xs[1], y, 112, h, "Front camera", "640x480, day / night", GREY_BG, "#a9a69b"))
    s.append(box(xs[2], y, 126, h, "YOLO11n (ONNX)", "people in the picture", GREEN_BG, GREEN))
    s.append(box(xs[3], y, 140, h, "Feet ranging + Kalman", "tracks in metres", BLUE_BG, BLUE))
    s.append(box(xs[4], y, 190, h, "Brain: LSTM v3 (ONNX)", "next 3.2 s per person", GREEN_BG, GREEN))
    for a, b, w in ((xs[0], xs[1], 112), (xs[1], xs[2], 112), (xs[2], xs[3], 126), (xs[3], xs[4], 140)):
        s.append(arrow(a + w, y + h / 2, b - 2, y + h / 2))
    # second row of lane 1: rules, planner, car
    y2 = 86
    s.append(box(548, y2, 190, 44, "Motion gate + wobble rule", "from failure analysis", WARM_BG, WARM))
    s.append(box(338, y2, 190, 44, "Planner (shared)", "4 s ahead, keeps 0.5 m", BLUE_BG, BLUE))
    s.append(box(128, y2, 190, 44, "Car drives", "steer + speed, 10 Hz", GREY_BG, "#a9a69b"))
    s.append(arrow(643, y + h, 643, y2 - 2))
    s.append(arrow(548, y2 + 22, 530, y2 + 22))
    s.append(arrow(338, y2 + 22, 320, y2 + 22))
    s.append(f'<path d="M128,{y2 + 22} H40 V{y + h + 2}" fill="none" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#ah{INK[1:]})"/>')
    s.append(f'<text x="46" y="{y + h + 13}" class="al">the scene moves on</text>')
    # lane 2: deployed service + monitoring
    y3 = 154
    s.append(f'<line x1="0" y1="{y3 - 12}" x2="{W}" y2="{y3 - 12}" stroke="{LINE}" stroke-width="1"/>')
    s.append(f'<text x="2" y="{y3 + 2}" class="lane">DEPLOYED SERVICE (DOCKER COMPOSE) AND MONITORING</text>')
    y4 = y3 + 12
    s.append(box(2, y4, 150, 52, "Client", "browser demo, curl, load test", GREY_BG, "#a9a69b"))
    s.append(box(186, y4, 210, 52, "FastAPI + ONNX Runtime", "/predict  /detect  /health  /metrics", GREEN_BG, GREEN))
    s.append(box(430, y4, 140, 52, "Prometheus", "every 5 s, 4 alert rules", WARM_BG, WARM))
    s.append(box(600, y4, 138, 52, "Grafana", "latency, errors, drift", WARM_BG, WARM))
    s.append(arrow(152, y4 + 26, 184, y4 + 26))
    s.append(arrow(430, y4 + 26, 398, y4 + 26, WARM))
    s.append(f'<text x="414" y="{y4 + 44}" text-anchor="middle" class="al">scrape</text>')
    s.append(arrow(600, y4 + 26, 572, y4 + 26, WARM))
    s.append(f'<text x="2" y="{y4 + 74}" class="al">Same ONNX models as the car (checked within 0.5 mm). Image 172 MB, non-root, health check. '
             f'Free in-browser demo on Hugging Face.</text>')
    s.append("</svg>")
    return "".join(s)


def results():
    rows = [("Perfect positions (simulator)", "Reactive (baseline)", 52, "#8d8a80"),
            ("", "Constant velocity", 1, BLUE), ("", "LSTM v3", 2, GREEN),
            ("The car's own camera", "Constant velocity", 2, BLUE), ("", "LSTM v3", 4, GREEN)]
    W, rowh, x0, bw = 352, 18, 122, 170
    H = 16 + rowh * len(rows) + 2 * 15 + 4
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">',
         f'<style>.g{{font:600 10px Inter,system-ui,sans-serif;fill:{MUTED}}} .n{{font:10.5px Inter,system-ui,sans-serif;fill:{INK}}}'
         f' .v{{font:600 10.5px Inter,system-ui,sans-serif;fill:{INK}}}</style>']
    for k in (0, 25, 50):
        x = x0 + bw * k / 52
        s.append(f'<line x1="{x}" y1="12" x2="{x}" y2="{H - 6}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{x}" y="9" text-anchor="middle" class="g">{k}%</text>')
    y = 14
    for i, (grp, name, val, col) in enumerate(rows):
        if grp:
            s.append(f'<text x="0" y="{y + 11}" class="g">{grp}</text>')
            y += 15
        s.append(f'<text x="{x0 - 8}" y="{y + 12}" text-anchor="end" class="n">{name}</text>')
        w = max(3, bw * val / 52)
        s.append(f'<rect x="{x0}" y="{y + 2}" width="{w}" height="12" rx="3" fill="{col}"/>')
        s.append(f'<text x="{x0 + w + 6}" y="{y + 12}" class="v">{val}%</text>')
        y += rowh
    s.append("</svg>")
    return "".join(s)


HTML = f"""<!doctype html><html><head><meta charset="utf-8"><title>See You Coming - one-page summary</title>
<style>
@page {{ size: Letter; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 11px/1.38 Inter, system-ui, -apple-system, "Segoe UI", sans-serif; color: {INK}; background: #fff; }}
.page {{ width: 8.5in; height: 11in; padding: 0.34in 0.45in 0.24in; display: flex; flex-direction: column; gap: 8px; }}
header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; border-bottom: 3px solid {GREEN}; padding-bottom: 7px; }}
h1 {{ font-size: 31px; line-height: 1.05; margin: 0; letter-spacing: -0.02em; }}
h1 span {{ color: {GREEN}; }}
.tag {{ font-size: 14px; margin: 4px 0 4px; color: {INK}; }}
.who {{ font-size: 11.5px; color: {MUTED}; }}
.qrs {{ display: flex; gap: 10px; flex: none; }}
.qr {{ text-align: center; flex: none; }}
.qr svg {{ width: 1.18in; height: 1.18in; display: block; }}
.qr div {{ font: 600 10px Inter, system-ui, sans-serif; color: {INK}; margin-top: 2px; }}
h2 {{ font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: {GREEN}; margin: 0 0 5px; }}
.problem {{ font-size: 12.2px; line-height: 1.38; margin: 0; }}
.card {{ border: 1px solid {LINE}; border-radius: 9px; padding: 8px 11px; }}
.cols {{ display: grid; grid-template-columns: 0.92fr 1.08fr; gap: 11px; }}
ul {{ margin: 0; padding-left: 15px; }}
li {{ margin: 0 0 3px; }}
.issue {{ background: {WARM_BG}; border-left: 3px solid {WARM}; padding: 6px 8px; border-radius: 4px; margin-top: 6px; }}
.big {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 7px; }}
.num {{ background: {GREY_BG}; border-radius: 7px; padding: 6px 8px; }}
.num b {{ font-size: 18px; display: block; line-height: 1.1; }}
.num span {{ color: {MUTED}; font-size: 10px; }}
.take li {{ margin-bottom: 3px; font-size: 11px; }}
.note {{ color: {MUTED}; font-size: 9.6px; margin-top: 4px; }}
footer {{ margin-top: auto; border-top: 1px solid {LINE}; padding-top: 5px; color: {MUTED}; font-size: 8.4px; line-height: 1.35; }}
</style></head><body><div class="page">

<header>
  <div>
    <h1>See <span>You</span> Coming</h1>
    <div class="tag">A self-driving car that predicts where pedestrians will walk</div>
    <div class="who"><b>Kartikeya Anirudh Pisipati</b> &nbsp;·&nbsp; M.S. AI Systems, University of Florida &nbsp;·&nbsp; Fall 2026</div>
  </div>
  <div class="qrs"><div class="qr">{qr_svg}<div>Code &amp; results</div></div><div class="qr">{qr_demo}<div>Try the demo</div></div></div>
</header>

<section>
  <h2>The problem</h2>
  <p class="problem">A car that only reacts to where people <i>are</i> brakes too late for someone stepping into the road.
  This project predicts each pedestrian's next 3.2 s from the car's own camera, plans around it, and tests whether a learned predictor
  is safer than a simple one, in closed-loop simulation.</p>
</section>

<section class="card">
  <h2>Architecture (as deployed)</h2>
  {diagram()}
</section>

<div class="cols">
  <section class="card">
    <h2>Data</h2>
    <ul>
      <li><b>Source:</b> a PyBullet town simulator: scripted and random pedestrians, traffic, day and night.</li>
      <li><b>LSTM:</b> 500 simulated episodes, 471,784 training and 56,021 validation examples (2.8 s in, 3.2 s out).</li>
      <li><b>YOLO11n:</b> 2,717 auto-labelled camera pictures, plus a night / shadow set.</li>
      <li><b>Evaluation:</b> 100 fresh scenes, run once on frozen code: 500 paired runs.</li>
    </ul>
    <div class="issue"><b>The issue that mattered:</b> real camera error is heavy-tailed (median 0.25 m, but 28% of moments over 1 m off),
    unlike the Gaussian noise the LSTM was trained on.</div>
  </section>

  <section class="card">
    <h2>Results (final evaluation, 100 fresh scenes)</h2>
    <div style="font-size:10.5px;color:{MUTED};margin-bottom:3px">Runs in which the car touched a person</div>
    {results()}
    <div class="big">
      <div class="num"><b>52% → 1–2%</b><span>touching a person: reactive vs predictive (p &lt; 0.001)</span></div>
      <div class="num"><b>6.5 ms</b><span>p95 latency of the prediction API vs a 100 ms target (car plans every 0.1 s); 0 errors in 2,247 requests</span></div>
    </div>
  </section>
</div>

<section class="card">
  <h2>Key takeaways</h2>
  <ul class="take">
    <li><b>Prediction is what makes the car safe:</b> runs touching a person drop from 52% to 1–2%.</li>
    <li><b>The learned model did not beat the simple one on the road:</b> the LSTM has 19% lower error offline, but driving on its own camera
      it matched constant velocity (94 vs 97 successful runs, no difference detected). Camera error, not the predictor, is the bottleneck.</li>
    <li><b>Closed-loop testing found what offline tests hid:</b> two rules from failure analysis (motion gate, wobble rule) fixed the LSTM's
      stalls; a model trained on real camera errors was 27% better offline and worse in the car.</li>
  </ul>
  <div class="note">Limits: simulation only; one town; the planner cannot reverse. Models: huggingface.co/anirudh98492/see-you-coming</div>
</section>

<footer>
  Built with PyBullet, Ultralytics YOLO11, PyTorch, ONNX Runtime, FastAPI, Docker, Prometheus and Grafana. References: Hochreiter &amp; Schmidhuber (1997), LSTM;
  Ribeiro et al. (2016), LIME; Kalman (1960); exact Clopper–Pearson intervals and McNemar tests for the paired comparisons. QR codes: {REPO.replace("https://", "")} · {DEMO.replace("https://", "")}
</footer>
</div></body></html>"""

open("onepager.html", "w").write(HTML)


async def pdf():
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page()
        await pg.goto("file://" + __import__("os").path.abspath("onepager.html"))
        await pg.pdf(path="SeeYouComing_OnePager.pdf", format="Letter", print_background=True,
                     margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        pg2 = await b.new_page(viewport={"width": 816, "height": 1056}, device_scale_factor=1.5)
        await pg2.goto("file://" + __import__("os").path.abspath("onepager.html"))
        await pg2.screenshot(path="preview.png", full_page=True)
        h = await pg2.evaluate("document.querySelector('.page').scrollHeight")
        print("page height px", h, "(Letter = 1056)")
        await b.close()

asyncio.run(pdf())
print("QR version", qr_v)
