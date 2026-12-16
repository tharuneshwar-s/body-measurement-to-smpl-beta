// High-level fitting for the app: initial guess + LM fit, for Anny (adults and children) and SMPL-X.

import { fitLM, mlpForward } from "./fit.js";
import { logit, sigmoid } from "./linalg.js";
import { MEASUREMENTS } from "./measure.js";
import { SMPLX_PRIOR } from "./smplx.js";

const interp = (xs, ys, x) => {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 1;
  while (xs[i] < x) i++;
  const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[i - 1] + t * (ys[i] - ys[i - 1]);
};

/** Anny's age-conditioned slider means for a child of `years` (2–20) and sex (0 boy, 1 girl). */
export function childSliders(manifest, years, sex) {
  const ch = manifest.children;
  const table = ch[sex ? "girls" : "boys"];
  const pheno = {
    gender: sex ? 1 : 0,
    age: interp(ch.years, ch.age_slider, years),
    height: interp(ch.years, table.height, years),
    weight: interp(ch.years, table.weight, years),
    muscle: interp(ch.years, table.muscle, years),
    proportions: interp(ch.years, table.proportions, years),
  };
  return manifest.phenotypes.map((p) => pheno[p]);
}

/**
 * @param {import("./anny.js").Anny} anny
 * @param {object} req { sex: 0|1, targets: number[17] (NaN = not given), childYears: number|null,
 *   init: "mlp" (default: MLP guess, then fit) | "prior" (fit from the average adult) | "mlp-only" (no fit) }
 */
export function fitAnny(anny, { sex, targets, childYears = null, init = "mlp" }) {
  const t0 = performance.now();
  const mask = targets.map((x) => Number.isFinite(x));
  const toCoeffs = (z) => anny.coeffs(Array.from(z, sigmoid));
  const ageIdx = anny.phenotypes.indexOf("age");
  const genderIdx = anny.phenotypes.indexOf("gender");
  // Gender is the chosen sex, not a free parameter: left free it trades off against the other sliders
  // and makes the fit jump between distant bodies for nearly identical inputs.
  let z0;
  const freeze = [genderIdx];
  if (childYears != null) {
    z0 = Float64Array.from(childSliders(anny.manifest, childYears, sex), logit);
    freeze.push(ageIdx);
  } else if (init === "prior") {
    z0 = new Float64Array(anny.phenotypes.length);
    z0[ageIdx] = logit(anny.manifest.fit.adult_age_slider);
  } else {
    z0 = mlpForward(anny.mlp, targets, mask, sex);
  }
  z0[genderIdx] = logit(sex);
  const { prior, iters, tol } = anny.manifest.fit;
  const res = fitLM({ measurer: anny.measurer, toCoeffs, target: targets, mask, sex, z0, prior,
    iters: init === "mlp-only" ? 0 : iters, tol, freeze });
  return finish(anny.measurer, toCoeffs(res.z), sex, res, t0, { pheno: Array.from(res.z, sigmoid) });
}

/** SMPL-X β10 from the prior mean (no shipped MLP: it would be derived from SMPL-X). */
export function fitSmplx(smplx, { sex, targets }) {
  const t0 = performance.now();
  const mask = targets.map((x) => Number.isFinite(x));
  const toCoeffs = (z) => z;
  const res = fitLM({ measurer: smplx.measurer, toCoeffs, target: targets, mask, sex,
    z0: new Float64Array(10), prior: SMPLX_PRIOR, iters: 30, tol: 1e-6 });
  return finish(smplx.measurer, res.z, sex, res, t0, { betas: Array.from(res.z) });
}

function finish(measurer, c, sex, res, t0, extra) {
  const loops = {};
  const { m, v } = measurer.measure(c, sex, { loops, verts: new Float32Array(measurer.body.template.length) });
  return {
    ...extra,
    measurements: Object.fromEntries(MEASUREMENTS.map((k, i) => [k, m[i]])),
    positions: v,
    loops,
    evals: res.evals,
    ms: performance.now() - t0,
  };
}
