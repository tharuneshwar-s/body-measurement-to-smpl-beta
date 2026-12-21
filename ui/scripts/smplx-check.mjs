// SMPL-X browser mode vs the research measurer (needs your own SMPL-X files; nothing SMPL-X is committed).
// Usage: node scripts/smplx-check.mjs   (after writing research/data/web/smplx_ref.json)
import { readFileSync } from "node:fs";
import { loadSmplx } from "../src/engine/smplx.js";
import { MEASUREMENTS } from "../src/engine/measure.js";

const root = new URL("..", import.meta.url);
const dir = process.env.SMPLX_MODEL_PATH ?? new URL("../server/models/body_models/smplx/", root);
const ref = JSON.parse(readFileSync(new URL("../research/data/web/smplx_ref.json", root)));
const models = ["SMPLX_MALE.npz", "SMPLX_FEMALE.npz"].map((f) => {
  const b = readFileSync(new URL(f, dir));
  return loadSmplx(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
});
const diff = MEASUREMENTS.map(() => []);
for (const r of ref) {
  const { m } = models[r.sex].measurer.measure(Float64Array.from(r.betas), r.sex);
  MEASUREMENTS.forEach((k, i) => diff[i].push(Math.abs(m[i] - r.measurements[i]) * (k === "weight" ? 1 : 10)));
}
for (const [i, k] of MEASUREMENTS.entries()) {
  const d = diff[i];
  console.log(`${k.padEnd(17)} mean ${(d.reduce((a, b) => a + b) / d.length).toFixed(2)}  max ${Math.max(...d).toFixed(2)} ${k === "weight" ? "kg" : "mm"}`);
}
