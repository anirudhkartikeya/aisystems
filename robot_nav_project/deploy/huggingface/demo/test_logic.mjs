import * as L from './logic.js';
import fs from 'fs';
const cases = JSON.parse(fs.readFileSync(process.argv[2]));
const meta = cases.meta; let bad = 0;
for (const c of cases.items) {
  const g = L.gatedStill(c.h), w = L.wobbling(c.h), v = L.velocity(c.h);
  const inp = L.lstmInputs(c.h, meta, c.ctx ?? false);
  const dx = Math.max(...Array.from(inp.x).map((a, i) => Math.abs(a - c.x[i])));
  const dcv = Math.max(...Array.from(inp.cv).map((a, i) => Math.abs(a - c.cv[i])));
  const ok = g === c.gate && w === c.wob && Math.abs(v[0] - c.v[0]) < 1e-9 && Math.abs(v[1] - c.v[1]) < 1e-9 && dx < 1e-5 && dcv < 1e-5;
  if (!ok) { bad++; console.log('MISMATCH', c.name, g, c.gate, w, c.wob, v, c.v, dx, dcv); }
}
console.log(`${cases.items.length - bad}/${cases.items.length} cases identical to predictor.py`);
