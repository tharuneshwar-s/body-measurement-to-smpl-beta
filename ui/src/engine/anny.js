// Anny (NAVER, Apache-2.0 / CC0) loaded from the static bundle written by research/scripts/export_web.py.

import { LinearBody } from "./body.js";
import { halfToFloat } from "./linalg.js";
import { Measurer } from "./measure.js";

const TYPED = { float32: Float32Array, float16: Uint16Array, uint16: Uint16Array, uint8: Uint8Array };

function view(buffer, layout, name) {
  const { offset, dtype, shape } = layout[name];
  const T = TYPED[dtype];
  const n = shape.reduce((a, b) => a * b, 1);
  const arr = new T(buffer, offset, n);
  return dtype === "float16" ? halfToFloat(arr) : arr;
}

function interpCoeffs(value, anchors, extrapolate) {
  const n = anchors.length;
  let x = value;
  if (!extrapolate) x = Math.min(Math.max(x, anchors[0]), anchors[n - 1]);
  let idx = 0;
  while (idx < n && anchors[idx] < x) idx++;          // searchsorted(side="left")
  idx = Math.min(Math.max(idx, 1), n - 1);
  const lo = anchors[idx - 1];
  const hi = anchors[idx];
  const alpha = (x - lo) / (hi - lo);
  const w = new Array(n).fill(0);
  w[idx - 1] = 1 - alpha;
  w[idx] = alpha;
  return w;
}

export class Anny {
  constructor(manifest, buffer) {
    this.manifest = manifest;
    const L = manifest.layout;
    const nb = manifest.bones.length;
    const K = L.blendshapes.shape[0];
    this.phenotypes = manifest.phenotypes;
    this.projection = view(buffer, L, "projection");
    this.mask = view(buffer, L, "variation_mask");
    this.nVar = L.variation_mask.shape[1];
    this.nRaw = L.variation_mask.shape[0];
    this.K = K;
    this.body = new LinearBody({
      template: view(buffer, L, "template"),
      dirs: view(buffer, L, "blendshapes"),
      faces: view(buffer, L, "faces"),
      jointTemplate: Float64Array.from(view(buffer, L, "bone_heads")),
      jointDirs: Float64Array.from(view(buffer, L, "bone_blendshapes")),
    });
    if (this.body.nJoints !== nb) throw new Error("bone count mismatch");
    const circumferences = {};
    for (const [name, c] of Object.entries(manifest.circumferences)) {
      circumferences[name] = { landmarks: c.landmarks, edges: view(buffer, L, `edges_${name}`), normal: c.normal };
    }
    this.measurer = new Measurer(this.body,
      { landmarks: manifest.landmarks, lengths: manifest.lengths, circumferences }, manifest.density);
    this.mlp = {
      layers: manifest.mlp.layers.map(({ w, b }) => ({
        w: view(buffer, L, w), b: view(buffer, L, b), nIn: L[w].shape[0], nOut: L[w].shape[1],
      })),
      measMean: view(buffer, L, "mlp_meas_mean"),
      measStd: view(buffer, L, "mlp_meas_std"),
      zMean: view(buffer, L, "mlp_z_mean"),
      zStd: view(buffer, L, "mlp_z_std"),
    };
  }

  static async load(baseUrl) {
    const [manifest, buffer] = await Promise.all([
      fetch(`${baseUrl}/anny.json`).then((r) => r.json()),
      fetch(`${baseUrl}/anny.bin`).then((r) => r.arrayBuffer()),
    ]);
    return new Anny(manifest, buffer);
  }

  /** 6 sliders in [0,1] (manifest.phenotypes order) -> K blendshape coefficients. */
  coeffs(pheno) {
    const value = Object.fromEntries(this.phenotypes.map((p, i) => [p, pheno[i]]));
    const phens = [];
    for (const group of Object.keys(this.manifest.variation_groups)) {
      if (group === "race") phens.push(1 / 3, 1 / 3, 1 / 3);
      else phens.push(...interpCoeffs(value[group] ?? 0.5, this.manifest.anchors[group], this.manifest.extrapolate));
    }
    const { mask, projection, nVar, nRaw, K } = this;
    const c = new Float64Array(K);
    for (let r = 0; r < nRaw; r++) {
      let w = 1;
      for (let j = 0; j < nVar; j++) if (mask[r * nVar + j]) w *= phens[j];
      if (w === 0) continue;
      const off = r * K;
      for (let k = 0; k < K; k++) c[k] += w * projection[off + k];
    }
    return c;
  }
}
