// Levenberg-Marquardt fit of body parameters z to any subset of measurements
// (port of research/bodybench/web.py fit). Cost = mean squared % error on the given measurements
// + prior · |z - z0|². Jacobian: finite differences of the cheap partial measurements, analytic
// gradient for weight.

import { solveSPD } from "./linalg.js";
import { WEIGHT } from "./measure.js";

export function fitLM({ measurer, toCoeffs, target, mask, sex, z0, prior, freeze = [], iters = 30, eps = 1e-3,
  tol = 1e-6 }) {
  const idx = [];
  mask.forEach((m, i) => { if (m) idx.push(i); });
  const geo = idx.filter((i) => i !== WEIGHT);
  const hasW = Boolean(mask[WEIGHT]);
  const free = [];
  for (let i = 0; i < z0.length; i++) if (!freeze.includes(i)) free.push(i);
  const nr = idx.length + free.length;
  const nf = free.length;
  const sw = 1 / Math.sqrt(Math.max(idx.length, 1));
  const sp = Math.sqrt(prior);
  const row = new Map(idx.map((k, i) => [k, i]));

  // Two vertex buffers: the accepted state's and the trial's (swapped on acceptance), so the
  // weight gradient reuses the accepted decode instead of decoding again.
  let vCur = new Float32Array(measurer.body.template.length);
  let vTry = new Float32Array(measurer.body.template.length);
  const residual = (z, out) => {
    const { m } = measurer.measure(toCoeffs(z), sex, { verts: out });
    const r = new Float64Array(nr);
    idx.forEach((k, i) => { r[i] = ((m[k] - target[k]) / target[k]) * 100 * sw; });
    free.forEach((k, j) => { r[idx.length + j] = sp * (z[k] - z0[k]); });
    return { r, m };
  };
  const sq = (r) => r.reduce((s, x) => s + x * x, 0);

  let z = Float64Array.from(z0);
  let { r, m } = residual(z, vCur);
  let cost = sq(r);
  let lam = 1e-2;
  let evals = 1;
  for (let it = 0; it < iters; it++) {
    const J = new Float64Array(nr * nf);
    const c = toCoeffs(z);
    const dc = [];
    free.forEach((k, j) => {
      const zp = Float64Array.from(z);
      zp[k] += eps;
      const cp = toCoeffs(zp);
      const d = new Float64Array(c.length);
      for (let q = 0; q < c.length; q++) d[q] = (cp[q] - c[q]) / eps;
      dc.push(d);
      if (geo.length) {
        const mp = measurer.measurePartial(cp);
        for (const g of geo) J[row.get(g) * nf + j] = ((mp[g] - m[g]) / target[g]) * 100 * sw / eps;
      }
      J[(idx.length + j) * nf + j] = sp;
    });
    if (hasW) {
      const gw = measurer.weightGrad(vCur, sex);
      const rw = row.get(WEIGHT);
      dc.forEach((d, j) => {
        let s = 0;
        for (let q = 0; q < d.length; q++) s += d[q] * gw[q];
        J[rw * nf + j] = (s / target[WEIGHT]) * 100 * sw;
      });
    }
    const g = new Float64Array(nf);
    const H = new Float64Array(nf * nf);
    for (let i = 0; i < nr; i++) {
      for (let a = 0; a < nf; a++) {
        const Ja = J[i * nf + a];
        if (Ja === 0) continue;
        g[a] += Ja * r[i];
        for (let b = 0; b < nf; b++) H[a * nf + b] += Ja * J[i * nf + b];
      }
    }
    let improved = false;
    let rel = 0;
    for (let tries = 0; tries < 6; tries++) {
      const A = Float64Array.from(H);
      for (let a = 0; a < nf; a++) A[a * nf + a] += lam * (H[a * nf + a] + 1e-9);
      const step = solveSPD(A, g.map((x) => -x), nf);
      const zn = Float64Array.from(z);
      free.forEach((k, j) => { zn[k] += step[j]; });
      const res = residual(zn, vTry);
      evals++;
      const cn = sq(res.r);
      if (cn < cost) {
        rel = (cost - cn) / Math.max(cost, 1e-12);
        z = zn; r = res.r; m = res.m; cost = cn;
        [vCur, vTry] = [vTry, vCur];
        lam = Math.max(lam / 3, 1e-6);
        improved = true;
        break;
      }
      lam *= 4;
    }
    if (!improved || rel < tol) break;
  }
  return { z, m, evals };
}

/** Masked MLP forward pass: measurements (17, NaN = missing) + mask + sex -> z. */
export function mlpForward(net, meas, mask, sex) {
  const n = meas.length;
  let x = new Float64Array(2 * n + 2);
  for (let i = 0; i < n; i++) {
    x[i] = mask[i] ? (meas[i] - net.measMean[i]) / net.measStd[i] : 0;
    x[n + i] = mask[i] ? 1 : 0;
  }
  x[2 * n + sex] = 1;
  net.layers.forEach(({ w, b, nIn, nOut }, li) => {
    const y = new Float64Array(nOut);
    for (let o = 0; o < nOut; o++) y[o] = b[o];
    for (let i = 0; i < nIn; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const off = i * nOut;
      for (let o = 0; o < nOut; o++) y[o] += xi * w[off + o];
    }
    if (li < net.layers.length - 1) for (let o = 0; o < nOut; o++) y[o] = y[o] / (1 + Math.exp(-y[o]));
    x = y;
  });
  return x.map((v, i) => v * net.zStd[i] + net.zMean[i]);
}
