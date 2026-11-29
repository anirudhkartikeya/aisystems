// logic.js - the same pre- and post-processing as service/predictor.py, in plain JavaScript (no libraries).
// A history is a list of [t, x, y] (seconds, metres), oldest first.
export const GATE_DIST = 0.25, GATE_WINDOW = 0.5;          // motion gate (idea: Anirudh)
export const VEL_WINDOW = 0.6, VEL_STILL = 0.15;
export const WOB_WINDOW = 2.0, WOB_FAST = 0.6, WOB_SLOW = 0.2, WOB_STEADY = 1.0;   // wobble flag (idea: Anirudh)

export function interp(t, ts, vs) {                            // numpy.interp
  if (t <= ts[0]) return vs[0];
  if (t >= ts[ts.length - 1]) return vs[vs.length - 1];
  let i = 1;
  while (ts[i] < t) i++;
  const f = (t - ts[i - 1]) / (ts[i] - ts[i - 1]);
  return vs[i - 1] + f * (vs[i] - vs[i - 1]);
}

export function velocity(h) {                                  // straight-line fit over the last 0.6 s
  const tEnd = h[h.length - 1][0];
  let pts = h.filter(p => p[0] >= tEnd - VEL_WINDOW - 1e-9);
  if (pts.length < 2) pts = h.slice(-2);
  const n = pts.length, tm = pts.reduce((a, p) => a + p[0], 0) / n;
  const xm = pts.reduce((a, p) => a + p[1], 0) / n, ym = pts.reduce((a, p) => a + p[2], 0) / n;
  let den = 0, nx = 0, ny = 0;
  for (const p of pts) { const d = p[0] - tm; den += d * d; nx += d * (p[1] - xm); ny += d * (p[2] - ym); }
  if (den < 1e-12) return [0, 0];
  const vx = nx / den, vy = ny / den;
  return Math.hypot(vx, vy) < VEL_STILL ? [0, 0] : [vx, vy];
}

export function gatedStill(h) {                                // moved <= 0.25 m in the last 0.5 s ?  (null = too short)
  const tEnd = h[h.length - 1][0];
  if (h[0][0] > tEnd - GATE_WINDOW + 1e-6) return null;
  const old = h.filter(p => p[0] <= tEnd - GATE_WINDOW + 1e-6).pop();
  const last = h[h.length - 1];
  return Math.hypot(last[1] - old[1], last[2] - old[2]) <= GATE_DIST;
}

function turned(vel, sp, lim) {
  const idx = sp.map((s, i) => [s, i]).filter(([s]) => s > 0.4).map(([, i]) => i);
  if (idx.length < 2) return false;
  for (const i of idx) for (const j of idx) {
    const dot = vel[i][0] * vel[j][0] + vel[i][1] * vel[j][1];
    if (dot < lim * sp[i] * sp[j]) return true;
  }
  return false;
}

export function wobbling(h) {
  const tEnd = h[h.length - 1][0];
  const span = Math.min(WOB_WINDOW + 0.5, tEnd - h[0][0]);
  if (span < WOB_STEADY + 0.5) return false;
  const ts = [];
  const n = Math.floor((span + 1e-9) / 0.25);
  for (let k = n; k >= 0; k--) ts.push(tEnd - k * 0.25);
  const T = h.map(p => p[0]), X = h.map(p => p[1]), Y = h.map(p => p[2]);
  const px = ts.map(t => interp(t, T, X)), py = ts.map(t => interp(t, T, Y));
  const vel = [], tv = [];
  for (let i = 2; i < ts.length; i++) { vel.push([(px[i] - px[i - 2]) / 0.5, (py[i] - py[i - 2]) / 0.5]); tv.push(ts[i]); }
  const sp = vel.map(v => Math.hypot(v[0], v[1]));
  const sel = (from) => tv.map((t, i) => t >= from - 1e-6 ? i : -1).filter(i => i >= 0);
  const w = sel(tEnd - WOB_WINDOW), l = sel(tEnd - WOB_STEADY);
  const spw = w.map(i => sp[i]), spl = l.map(i => sp[i]);
  const wob = (Math.max(...spw) > WOB_FAST && Math.min(...spw) < WOB_SLOW) || turned(w.map(i => vel[i]), spw, -0.3);
  const steady = (spl.every(s => s > 0.4) && !turned(l.map(i => vel[i]), spl, 0.7)) || spl.every(s => s < WOB_SLOW);
  return wob && !steady;
}

// The demo street: a straight road along x, centre line y = 0, kerbs at y = +-3.5 m, one zebra crossing centred at
// x = -5 (2 m wide), no cars and no other people. The 33 context numbers follow lstm_features.py exactly:
// kerb, to_road_x, to_road_y, on_road, xing_dx, xing_dy, xing_dist, xing_signal, xing_walk, on_xing, then 23 car /
// robot / people features (all absent here: zeros).
export const STREET = { half: 3.5, zebra: { x: -5.0, y: 0.0, width: 2.0 }, xingRange: 15.0 };
export function streetContext(x, y, st = STREET) {
  const c = new Array(33).fill(0);
  const kerb = Math.abs(y) - st.half;
  c[0] = Math.max(-8, Math.min(8, kerb)) / 4;
  const n = Math.max(Math.abs(y), 1e-6);
  c[1] = 0; c[2] = -y / n;                                     // unit direction to the closest point of the centre line
  c[3] = kerb < 0 ? 1 : 0;
  const rx = st.zebra.x - x, ry = st.zebra.y - y, d = Math.hypot(rx, ry);
  const sc = Math.min(1, st.xingRange / Math.max(d, 1e-6));
  c[4] = rx * sc / 10; c[5] = ry * sc / 10; c[6] = Math.min(d, st.xingRange) / 10;
  c[7] = 0; c[8] = 1;                                          // a zebra: no light, always "walk"
  c[9] = (Math.abs(x - st.zebra.x) <= st.zebra.width / 2 && Math.abs(y - st.zebra.y) <= st.half + 0.1) ? 1 : 0;
  return c;
}

// model inputs for one person: x (7 x 35: steps / scale, then the 33 normalised context numbers), cv (8 x 2).
// withContext = false: context at the training average (normalised 0), as the API does without context.
export function lstmInputs(h, meta, withContext = true) {
  const obs = meta.obs, pred = meta.pred, dt = meta.dt;
  const tEnd = h[h.length - 1][0];
  const T = h.map(p => p[0]), X = h.map(p => p[1]), Y = h.map(p => p[2]);
  const pts = [];
  for (let k = 0; k < obs; k++) { const t = tEnd - (obs - 1 - k) * dt; pts.push([interp(t, T, X), interp(t, T, Y)]); }
  const steps = [];
  for (let k = 1; k < obs; k++) steps.push([pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]]);
  const nCtx = meta.ctx_mean.length, nIn = 2 + nCtx;
  const x = new Float32Array((obs - 1) * nIn);
  steps.forEach((s, k) => {
    x[k * nIn] = s[0] / meta.scale; x[k * nIn + 1] = s[1] / meta.scale;
    if (withContext) {
      const c = streetContext(pts[k + 1][0], pts[k + 1][1]);
      for (let j = 0; j < nCtx; j++) x[k * nIn + 2 + j] = (c[j] - meta.ctx_mean[j]) / meta.ctx_std[j];
    }
  });
  const cv = new Float32Array(pred * 2);
  const last = steps[steps.length - 1];
  for (let k = 0; k < pred; k++) { cv[2 * k] = last[0] * (k + 1); cv[2 * k + 1] = last[1] * (k + 1); }
  return { x, cv, p0: pts[obs - 1], nIn };
}

export function cvPrediction(h, times) {
  const [vx, vy] = velocity(h), last = h[h.length - 1];
  return times.map(t => [last[1] + vx * t, last[2] + vy * t]);
}
