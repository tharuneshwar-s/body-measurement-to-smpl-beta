// Accuracy of the shipped engine on real people (Node, worker threads). Run by research/scripts/build_web.py.
//
//   node scripts/evaluate.mjs density   -> research/data/web/density.json
//   node scripts/evaluate.mjs eval      -> research/results/web_eval.json
//
// Same protocol as the research Q2: given height+weight (+waist, +chest+hip), report the error on the
// measurements NOT given, raw and after the per-measurement linear calibration learned on 256
// ANSUR-train people. The calibration and the per-measurement errors are what the app shows.
import { readFileSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { Anny } from "../src/engine/anny.js";
import { fitAnny } from "../src/engine/session.js";
import { MEASUREMENTS, IDX } from "../src/engine/measure.js";

const ROOT = new URL("..", import.meta.url);
const WEB = new URL("../research/data/web/", ROOT);
const SUBSETS = {
  "height+weight": ["height", "weight"],
  "+waist": ["height", "weight", "waist"],
  "+chest+hip": ["height", "weight", "waist", "chest", "hip"],
};
const LENGTHS = MEASUREMENTS.filter((m) => m !== "weight");

function loadAnny() {
  const manifest = JSON.parse(readFileSync(new URL("public/models/anny.json", ROOT)));
  const bin = readFileSync(new URL("public/models/anny.bin", ROOT));
  return new Anny(manifest, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
}

// ---------------------------------------------------------------- worker
if (!isMainThread) {
  const anny = loadAnny();
  anny.measurer.density = workerData.density;
  parentPort.on("message", ({ id, targets, sex, init, prior, volume }) => {
    anny.manifest.fit.prior = prior;
    const t0 = performance.now();
    const r = fitAnny(anny, { sex, targets, init });
    const out = { id, m: MEASUREMENTS.map((k) => r.measurements[k]), evals: r.evals, ms: performance.now() - t0 };
    if (volume) out.volume = Math.abs(anny.measurer.volume(r.positions));
    parentPort.postMessage(out);
  });
}

// ---------------------------------------------------------------- main
function pool(density, n = Math.max(1, cpus().length - 1)) {
  const workers = Array.from({ length: n }, () => new Worker(new URL(import.meta.url), { workerData: { density } }));
  return {
    async run(jobs) {
      const results = new Array(jobs.length);
      let next = 0;
      await Promise.all(workers.map((w) => new Promise((resolve, reject) => {
        const done = () => { w.off("message", onMessage); w.off("error", reject); resolve(); };
        const feed = () => {
          if (next >= jobs.length) { done(); return; }
          const id = next++;
          w.postMessage({ id, ...jobs[id] });
        };
        const onMessage = (msg) => { results[msg.id] = msg; feed(); };
        w.on("message", onMessage);
        w.once("error", reject);
        feed();
      })));
      return results;
    },
    close: () => Promise.all(workers.map((w) => w.terminate())),
  };
}

const masked = (row, names) => row.m.map((x, i) => (names.includes(MEASUREMENTS[i]) && x != null ? x : NaN));
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; };
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const errUnit = (k) => (k === "weight" ? 1 : 10);       // mm for lengths, kg for weight

function summarise(rows, preds, given) {
  const out = {};
  for (const ds of [...new Set(rows.map((r) => r.dataset))]) {
    const per = {};
    for (const [i, k] of MEASUREMENTS.entries()) {
      if (given.includes(k)) { per[k] = null; continue; }
      const e = [];
      rows.forEach((r, j) => { if (r.dataset === ds && r.m[i] != null) e.push(Math.abs(preds[j][i] - r.m[i]) * errUnit(k)); });
      per[k] = e.length ? mean(e) : null;
    }
    const ls = LENGTHS.map((k) => per[k]).filter((x) => x != null);
    out[ds] = { per_measurement: per, mean_mm: ls.length ? mean(ls) : null };
  }
  return out;
}

function fitLine(xs, ys) {
  const mx = mean(xs), my = mean(ys);
  let sxy = 0, sxx = 0;
  xs.forEach((x, i) => { sxy += (x - mx) * (ys[i] - my); sxx += (x - mx) ** 2; });
  const b = sxy / sxx;
  return [my - b * mx, b];
}

function calibration(calRows, calPreds, given) {
  const coef = {};
  for (const [i, k] of MEASUREMENTS.entries()) {
    if (given.includes(k)) continue;
    const xs = [], ys = [];
    calRows.forEach((r, j) => { if (r.m[i] != null) { xs.push(calPreds[j][i]); ys.push(r.m[i]); } });
    if (xs.length >= 10) coef[k] = fitLine(xs, ys);
  }
  return coef;
}

const applyCal = (preds, coef) => preds.map((p) => p.map((x, i) => {
  const c = coef[MEASUREMENTS[i]];
  return c ? c[0] + c[1] * x : x;
}));

async function density() {
  const sets = JSON.parse(readFileSync(new URL("eval_sets.json", WEB)));
  const rows = sets.density;
  const p = pool([1000, 1000]);
  const notWeight = MEASUREMENTS.filter((m) => m !== "weight");
  const res = await p.run(rows.map((r) => ({ targets: masked(r, notWeight), sex: r.sex, init: "prior", prior: 0.03,
    volume: true })));
  await p.close();
  const dens = [0, 1].map((s) => median(rows.map((r, j) => (r.sex === s ? r.m[IDX.weight] / res[j].volume : NaN))
    .filter(Number.isFinite)));
  writeFileSync(new URL("density.json", WEB), JSON.stringify({ density: dens, n: rows.length }, null, 1));
  console.log("density kg/m^3 [male, female]:", dens.map((d) => d.toFixed(1)).join(", "));
}

async function evaluate() {
  const sets = JSON.parse(readFileSync(new URL("eval_sets.json", WEB)));
  const { density: dens } = JSON.parse(readFileSync(new URL("density.json", WEB)));
  const p = pool(dens);
  const t0 = performance.now();
  const log = (...a) => console.log(`[${((performance.now() - t0) / 1000).toFixed(0).padStart(5)}s]`, ...a);

  // Prior weight: chosen on ANSUR-train subjects disjoint from the calibration slice.
  const tuning = {};
  for (const prior of [0.03, 0.1, 0.3]) {
    const errs = [];
    for (const subset of ["height+weight", "+chest+hip"]) {
      const given = SUBSETS[subset];
      const res = await p.run(sets.tune.map((r) => ({ targets: masked(r, given), sex: r.sex, init: "mlp", prior })));
      errs.push(summarise(sets.tune, res.map((x) => x.m), given)["ANSUR II"].mean_mm);
    }
    tuning[prior] = errs;
    log("tune prior", prior, errs.map((e) => e.toFixed(2)).join(" / "), "mm");
  }
  const prior = Number(Object.keys(tuning).reduce((a, b) => (mean(tuning[a]) <= mean(tuning[b]) ? a : b)));
  log("prior", prior);

  const runs = [], calib = {}, expected = {}, timing = {};
  for (const [subset, given] of Object.entries(SUBSETS)) {
    const preds = {};
    for (const init of ["prior", "mlp"]) {
      for (const set of ["eval", "cal"]) {
        const res = await p.run(sets[set].map((r) => ({ targets: masked(r, given), sex: r.sex, init, prior })));
        preds[`${init}:${set}`] = res;
      }
    }
    // "mlp" alone = the MLP's body measured without fitting: evaluated with a zero-iteration fit.
    for (const set of ["eval", "cal"]) {
      preds[`mlp0:${set}`] = await p.run(sets[set].map((r) => ({ targets: masked(r, given), sex: r.sex, init: "mlp-only",
        prior })));
    }
    for (const [method, key] of [["fit", "prior"], ["mlp", "mlp0"], ["mlp+fit", "mlp"]]) {
      const ev = preds[`${key}:eval`].map((x) => x.m);
      const cal = preds[`${key}:cal`].map((x) => x.m);
      const coef = calibration(sets.cal, cal, given);
      const entry = { subset, method, raw: summarise(sets.eval, ev, given),
        cal: summarise(sets.eval, applyCal(ev, coef), given) };
      runs.push(entry);
      if (method === "mlp+fit") {
        calib[subset] = coef;
        expected[subset] = entry.cal["ANSUR II"].per_measurement;
        const ms = preds[`${key}:eval`].map((x) => x.ms);
        timing[subset] = { median_ms: median(ms), max_ms: Math.max(...ms),
          mean_evals: mean(preds[`${key}:eval`].map((x) => x.evals)) };
      }
      const f = (s) => `${s["ANSUR II"].mean_mm.toFixed(1)}`;
      log(`${subset.padEnd(14)} ${method.padEnd(8)} ANSUR raw ${f(entry.raw)} cal ${f(entry.cal)} | `
        + `BodyM raw ${entry.raw.BodyM.mean_mm.toFixed(1)} cal ${entry.cal.BodyM.mean_mm.toFixed(1)}`);
    }
  }
  await p.close();
  const n = Object.fromEntries([...new Set(sets.eval.map((r) => r.dataset))]
    .map((d) => [d, sets.eval.filter((r) => r.dataset === d).length]));
  writeFileSync(new URL("../../results/web_eval.json", WEB), JSON.stringify({
    engine: "ui/src/engine (Node)", n, density: dens, prior, prior_tuning: tuning, runs, calibration: calib,
    expected_error: expected, timing_single_thread: timing,
  }, null, 1));
  log("wrote research/results/web_eval.json");
}

if (isMainThread) {
  const mode = process.argv[2];
  if (mode === "density") await density();
  else if (mode === "eval") await evaluate();
  else { console.error("usage: node scripts/evaluate.mjs density|eval"); process.exit(2); }
}
