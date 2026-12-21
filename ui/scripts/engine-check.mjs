// Engine check (Node): JS engine vs the Python reference fixtures, plus fit timing.
// Usage: node scripts/engine-check.mjs   (after research/scripts/export_web.py)
import { readFileSync } from "node:fs";
import { Anny } from "../src/engine/anny.js";
import { fitAnny } from "../src/engine/session.js";
import { MEASUREMENTS, IDX } from "../src/engine/measure.js";

const root = new URL("..", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("public/models/anny.json", root)));
const bin = readFileSync(new URL("public/models/anny.bin", root));
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const fx = JSON.parse(readFileSync(new URL("src/engine/fixtures/parity.json", root)));
const anny = new Anny(manifest, buffer);

let worstCoeff = 0, worstVert = 0, worstLen = 0, worstW = 0;
for (const s of fx.shapes) {
  const c = anny.coeffs(s.pheno);
  s.coeffs_head.forEach((x, i) => { worstCoeff = Math.max(worstCoeff, Math.abs(c[i] - x)); });
  const { m, v } = anny.measurer.measure(c, s.sex);
  for (const [vi, ref] of [[0, s.vertex_0], [5000, s.vertex_5000]]) {
    for (let a = 0; a < 3; a++) worstVert = Math.max(worstVert, Math.abs(v[vi * 3 + a] - ref[a]) * 1000);
  }
  MEASUREMENTS.forEach((k, i) => {
    const d = Math.abs(m[i] - s.measurements[i]);
    if (i === IDX.weight) worstW = Math.max(worstW, d);
    else worstLen = Math.max(worstLen, d * 10);
  });
}
console.log(`coeffs max |Δ| ${worstCoeff.toExponential(2)}; vertex max |Δ| ${worstVert.toFixed(4)} mm`);
console.log(`measurements max |Δ| ${worstLen.toFixed(3)} mm, weight ${worstW.toFixed(4)} kg`);

// Full fit from the same target as the Python fixture (MLP init + LM).
const targets = fx.mlp.target.map((x, i) => (fx.mlp.mask[i] ? x : NaN));
const t0 = performance.now();
const res = fitAnny(anny, { sex: fx.mlp.sex, targets });
const ms = performance.now() - t0;
const zPy = fx.fit.z;
const zJs = res.pheno.map((p) => Math.log(p / (1 - p)));
const dz = Math.max(...zJs.map((z, i) => Math.abs(z - zPy[i])));
const dm = Math.max(...MEASUREMENTS.map((k, i) => (i === IDX.weight ? 0 : Math.abs(res.measurements[k] - fx.fit.measurements[i]) * 10)));
console.log(`fit: ${ms.toFixed(0)} ms, ${res.evals} full evals; |Δz| ${dz.toFixed(4)}; measurements max |Δ| vs Python ${dm.toFixed(3)} mm`);

// Timing over real adults (ANSUR II test subjects) and children, with typical input subsets.
const times = [];
const evals = [];
for (let i = 0; i < fx.subjects.length; i++) {
  const s = fx.subjects[i];
  for (const given of [["height", "weight"], ["height", "weight", "waist"], ["height", "weight", "waist", "chest", "hip"]]) {
    const t = MEASUREMENTS.map((k, j) => (given.includes(k) ? s.measurements[j] : NaN));
    const a = performance.now();
    evals.push(fitAnny(anny, { sex: s.sex, targets: t }).evals);
    times.push(performance.now() - a);
  }
  const t = MEASUREMENTS.map((k, j) => (["height", "weight"].includes(k) ? s.measurements[j] : NaN));
  const a = performance.now();
  fitAnny(anny, { sex: s.sex, targets: t, childYears: 6 + i });
  times.push(performance.now() - a);
}
times.sort((a, b) => a - b);
console.log(`fit timing over ${times.length} fits: median ${times[times.length >> 1].toFixed(0)} ms, `
  + `max ${times[times.length - 1].toFixed(0)} ms; adult full evals mean ${(evals.reduce((a, b) => a + b) / evals.length).toFixed(1)}`);
const pass = worstVert < 0.5 && worstLen < 0.5 && dm < 0.5;
console.log(pass ? "ENGINE PARITY OK" : "ENGINE PARITY FAILED");
process.exit(pass ? 0 : 1);
