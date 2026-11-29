// app.js - the page: scenes, drawing, the ONNX model, the picture.
import * as L from './logic.js';

const canvas = document.getElementById('scene');
const ctx = canvas.getContext('2d');
const W = canvas.width, H = canvas.height;
const PX = 40;                                       // pixels per metre (24 m x 14 m)
const X0 = -12, Y1 = 7;                              // world x of the left edge, y of the top edge
const toPx = (x, y) => [(x - X0) * PX, (Y1 - y) * PX];
const toWorld = (px, py) => [px / PX + X0, Y1 - py / PX];
const ROAD = 3.5;                                    // road from y = -3.5 to 3.5 (2 lanes each way)
const HIST_S = 3.0, PRED_S = 3.2;

let meta = null, session = null;
let state = { name: 'walk', hist: null, truth: null };
let drawing = null;

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

// ---------- scenes: 3 s seen by the car, then 3.2 s of what the person really did (sampled every 0.1 s)
function rngFrom(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

const SCENES = {
  walk:   { label: 'Walking across', fn: (t) => [2.0, -5.5 + 1.3 * t] },
  stand:  { label: 'Standing at the kerb', fn: (t) => [1.0 + 0.02 * Math.sin(3 * t), -4.0 + 0.015 * Math.cos(2.3 * t)] },
  wobble: { label: 'Stop and go (wobble)', fn: (t) => {
      // walks 0.9 s, stands 0.8 s, walks 0.8 s, stands ... then steps out again
      const seg = [[0.9, 1.2], [0.8, 0], [0.8, 1.2], [1.0, 0], [9, 1.2]];
      let y = -5.0, tt = t;
      for (const [d, v] of seg) { const s = Math.min(d, tt); y += v * s; tt -= s; if (tt <= 0) break; }
      return [-1.0, y];
    } },
  turn:   { label: 'Turning back', fn: (t) => {
      const v = 1.3, tb = 2.4;                        // reaches the road, then turns back to the kerb
      const y = t < tb ? -4.8 + v * t : -4.8 + v * tb - v * (t - tb);
      return [3.5 + 0.15 * t, y];
    } },
  zebra:  { label: 'On the zebra crossing', fn: (t) => [-5.0, 5.4 - 1.2 * t] },
  pavement: { label: 'Along the pavement', fn: (t) => [6.0 - 1.3 * t, -5.0] },
  kerbstop: { label: 'Stopping at the kerb', fn: (t) => {
      // walks towards the road at 1.2 m/s, slows from t = 2.6 s and stops just before the kerb at t = 3.6 s
      const y0 = -7.5, v = 1.2, ts = 2.6, a = 1.2;
      if (t <= ts) return [4.0, y0 + v * t];
      const u = Math.min(t - ts, v / a);
      return [4.0, y0 + v * ts + v * u - 0.5 * a * u * u];
    } },
  tozebra: { label: 'Turning onto the zebra', fn: (t) => {
      // walks along the pavement to the zebra, then turns and crosses on it
      const v = 1.3, tt = 4.0 / v;
      return t <= tt ? [-9.0 + v * t, -5.0] : [-5.0, -5.0 + v * (t - tt)];
    } },
};

function makeScene(name) {
  const r = rngFrom(7 + name.length);
  const noisy = document.getElementById('noise').checked;
  const hist = [], truth = [];
  for (let k = 0; k <= Math.round((HIST_S + PRED_S) / 0.1); k++) {
    const t = +(k * 0.1).toFixed(3);
    let [x, y] = SCENES[name].fn(t);
    if (t <= HIST_S + 1e-9) {
      if (noisy) { x += 0.1 * gauss(r); y += 0.1 * gauss(r); }
      hist.push([t, x, y]);
    }
    if (t >= HIST_S - 1e-9) truth.push([t - HIST_S, x, y]);
  }
  return { name, hist, truth };
}

// ---------- the model
async function load() {
  meta = await (await fetch('lstm_v3.json')).json();
  session = await ort.InferenceSession.create('lstm_v3.onnx', { executionProviders: ['wasm'] });
  run();
}

async function predict(h) {
  const times = Array.from({ length: meta.pred + 1 }, (_, k) => +(k * meta.dt).toFixed(3));
  const out = { times, cv: L.cvPrediction(h, times), wob: L.wobbling(h), lstm: null, source: '', ms: null };
  const span = h[h.length - 1][0] - h[0][0];
  const gate = document.getElementById('gate').checked ? L.gatedStill(h) : null;
  if (gate) {
    const last = h[h.length - 1];
    out.lstm = times.map(() => [last[1], last[2]]);
    out.source = 'motion gate: stays put';
  } else if (span < (meta.obs - 1) * meta.dt - 1e-6) {
    out.lstm = out.cv;
    out.source = 'too short: constant velocity';
  } else {
    const inp = L.lstmInputs(h, meta, document.getElementById('ctx').checked);
    const feeds = { x: new ort.Tensor('float32', inp.x, [1, meta.obs - 1, inp.nIn]),
                    cv: new ort.Tensor('float32', inp.cv, [1, meta.pred, 2]) };
    const t0 = performance.now();
    const res = await session.run(feeds);
    out.ms = performance.now() - t0;
    const off = res[session.outputNames[0]].data;
    out.lstm = [[inp.p0[0], inp.p0[1]]];
    for (let k = 0; k < meta.pred; k++) out.lstm.push([inp.p0[0] + off[2 * k], inp.p0[1] + off[2 * k + 1]]);
    out.source = 'LSTM';
  }
  return out;
}

// ---------- drawing
function drawScene() {
  ctx.fillStyle = css('--walk'); ctx.fillRect(0, 0, W, H);
  const [, ry0] = toPx(0, ROAD), [, ry1] = toPx(0, -ROAD);
  ctx.fillStyle = css('--road'); ctx.fillRect(0, ry0, W, ry1 - ry0);
  ctx.fillStyle = css('--kerb'); ctx.fillRect(0, ry0 - 3, W, 3); ctx.fillRect(0, ry1, W, 3);
  ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.setLineDash([24, 18]); ctx.lineWidth = 2;
  for (const y of [-1.75, 1.75]) { const [, py] = toPx(0, y); ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(W, py); ctx.stroke(); }
  ctx.setLineDash([]); ctx.strokeStyle = 'rgba(255,255,255,0.8)'; ctx.lineWidth = 3;
  const [, cy] = toPx(0, 0); ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke();   // centre line
  // zebra crossing at x = -6 .. -4
  ctx.fillStyle = 'rgba(255,255,255,0.75)';
  for (let y = -ROAD + 0.3; y < ROAD; y += 0.9) { const [px, py] = toPx(-6, y + 0.5); ctx.fillRect(px, py, 2 * PX, 0.5 * PX); }
  // grid
  ctx.strokeStyle = 'rgba(128,128,128,0.18)'; ctx.lineWidth = 1;
  for (let x = Math.ceil(X0); x <= X0 + W / PX; x++) { const [px] = toPx(x, 0); ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke(); }
  for (let y = Math.floor(Y1); y >= Y1 - H / PX; y--) { const [, py] = toPx(0, y); ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(W, py); ctx.stroke(); }
}
function roundRect(x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }

function path(pts, color, width, dash, dots) {
  if (!pts || pts.length < 1) return;
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.lineJoin = 'round';
  ctx.beginPath(); pts.forEach((p, i) => { const [x, y] = toPx(p[0], p[1]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
  ctx.setLineDash([]);
  if (dots) { ctx.fillStyle = color; pts.forEach((p) => { const [x, y] = toPx(p[0], p[1]); ctx.beginPath(); ctx.arc(x, y, dots, 0, 7); ctx.fill(); }); }
}

function draw(result) {
  drawScene();
  const h = state.hist;
  if (!h || !h.length) return;
  if (state.truth) path(state.truth.map(p => [p[1], p[2]]), css('--truth'), 2.5, [6, 6], 0);
  path(h.map(p => [p[1], p[2]]), css('--hist'), 3, null, 0);
  if (result) {
    if (document.getElementById('showcv').checked) path(result.cv, css('--cv'), 2.5, [3, 4], 3);
    path(result.lstm, css('--lstm'), 3.5, null, 4.5);
  }
  const last = h[h.length - 1]; const [px, py] = toPx(last[1], last[2]);
  ctx.fillStyle = css('--hist'); ctx.beginPath(); ctx.arc(px, py, 7, 0, 7); ctx.fill();
  ctx.strokeStyle = css('--walk'); ctx.lineWidth = 2; ctx.stroke();
}

function fmt(m) { return m == null ? '–' : `${m.toFixed(2)} m`; }

async function run() {
  if (!session || !state.hist || state.hist.length < 2) { draw(null); return; }
  const r = await predict(state.hist);
  draw(r);
  document.getElementById('source').textContent = r.source;
  document.getElementById('ms').textContent = r.ms == null ? '–' : `${r.ms.toFixed(1)} ms`;
  const end = state.truth && state.truth.find(p => Math.abs(p[0] - PRED_S) < 1e-6);
  const err = (pts) => end ? Math.hypot(pts[pts.length - 1][0] - end[1], pts[pts.length - 1][1] - end[2]) : null;
  document.getElementById('eL').textContent = fmt(err(r.lstm));
  document.getElementById('eC').textContent = fmt(err(r.cv));
  const wob = document.getElementById('wob');
  wob.textContent = r.wob ? 'Wobbling: this person stopped and started (or turned back) and is not moving steadily yet. With the wobble rule the car waits for them.'
                          : 'Not wobbling: steady walking or standing.';
  wob.className = 'flag' + (r.wob ? ' warn' : '');
}

// ---------- controls
const presets = document.getElementById('presets');
function select(name) {
  for (const b of presets.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.name === name));
  if (name === 'draw') {
    state = { name, hist: null, truth: null };
    document.getElementById('hint').textContent = 'Press and drag on the street for at least 3 seconds, at walking pace, then let go. The model sees the last 2.8 s.';
    for (const id of ['source', 'eL', 'eC', 'ms']) document.getElementById(id).textContent = '–';
    document.getElementById('wob').textContent = '–';
    draw(null);
    return;
  }
  document.getElementById('hint').textContent = 'Grid: 1 m squares. Each dot of a prediction is 0.4 s apart.';
  state = makeScene(name);
  run();
}
for (const [name, s] of Object.entries(SCENES)) {
  const b = document.createElement('button'); b.textContent = s.label; b.dataset.name = name;
  b.onclick = () => select(name); presets.appendChild(b);
}
const db = document.createElement('button'); db.textContent = 'Draw your own'; db.dataset.name = 'draw';
db.onclick = () => select('draw'); presets.appendChild(db);

function pointer(e) {
  const r = canvas.getBoundingClientRect();
  return toWorld((e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height);
}
let last = null;
canvas.addEventListener('pointerdown', (e) => {
  if (state.name !== 'draw') select('draw');
  canvas.setPointerCapture(e.pointerId);
  last = pointer(e);
  const t0 = performance.now();
  state.hist = [[0, last[0], last[1]]];
  drawing = setInterval(() => {                      // sample the pointer every 0.1 s, like the car's 10 Hz tracker
    const t = (performance.now() - t0) / 1000;
    state.hist.push([+t.toFixed(3), last[0], last[1]]);
    const keep = state.hist.filter(p => p[0] >= t - 4.0);  // the car keeps about 3 s of track history
    state.hist = keep.length >= 2 ? keep : state.hist;
    run();
  }, 100);
});
canvas.addEventListener('pointermove', (e) => { if (drawing) last = pointer(e); });
const stop = () => { if (drawing) { clearInterval(drawing); drawing = null; run(); } };
canvas.addEventListener('pointerup', stop);
canvas.addEventListener('pointercancel', stop);
for (const id of ['gate', 'showcv', 'ctx']) document.getElementById(id).addEventListener('change', run);
document.getElementById('noise').addEventListener('change', () => { if (state.name !== 'draw') select(state.name); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', run);

select('walk');
load().catch((e) => { document.getElementById('source').textContent = 'model failed to load: ' + e.message; });
