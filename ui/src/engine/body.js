// A linear body: vertices = template + Σ_k c_k · dirs_k, joints = jointTemplate + Σ_k c_k · jointDirs_k.
// Anny maps its sliders to c (coeffs); SMPL-X uses its betas directly as c.

export class LinearBody {
  /**
   * @param {object} o
   * @param {Float32Array} o.template  (V*3)
   * @param {Float32Array} o.dirs      (K*V*3), row k = offsets of direction k
   * @param {Uint16Array|Uint32Array} o.faces (F*3)
   * @param {Float64Array} o.jointTemplate (J*3)
   * @param {Float64Array} o.jointDirs (K*J*3)
   */
  constructor({ template, dirs, faces, jointTemplate, jointDirs }) {
    this.template = template;
    this.dirs = dirs;
    this.faces = faces;
    this.nVerts = template.length / 3;
    this.K = dirs.length / template.length;
    this.jointTemplate = jointTemplate;
    this.jointDirs = jointDirs;
    this.nJoints = jointTemplate.length / 3;
    this.sub = null;
  }

  /** Full decode into `out` (Float32Array V*3; f32 accumulation is ~0.1 µm accurate here). */
  vertices(c, out = new Float32Array(this.template.length)) {
    const n = this.template.length;
    const { dirs } = this;
    out.set(this.template);
    for (let k = 0; k < this.K; k++) {
      const ck = c[k];
      if (ck === 0) continue;
      const d = dirs.subarray(k * n, (k + 1) * n);
      for (let i = 0; i < n; i++) out[i] += ck * d[i];
    }
    return out;
  }

  /** Restrict partial decodes to these vertex indices (sorted, unique). */
  setSubset(indices) {
    const m = indices.length;
    const n = this.template.length;
    const tpl = new Float64Array(m * 3);
    const dirs = new Float32Array(this.K * m * 3);
    for (let j = 0; j < m; j++) {
      const v = indices[j] * 3;
      for (let a = 0; a < 3; a++) tpl[j * 3 + a] = this.template[v + a];
    }
    for (let k = 0; k < this.K; k++) {
      for (let j = 0; j < m; j++) {
        const v = indices[j] * 3;
        for (let a = 0; a < 3; a++) dirs[(k * m + j) * 3 + a] = this.dirs[k * n + v + a];
      }
    }
    this.sub = { indices, tpl, dirs, m };
  }

  /** Decode only the subset vertices, writing them into `out` (full-size V*3 array). */
  verticesPartial(c, out) {
    const { indices, tpl, dirs, m } = this.sub;
    const n = m * 3;
    const tmp = new Float64Array(n);
    tmp.set(tpl);
    for (let k = 0; k < this.K; k++) {
      const ck = c[k];
      if (ck === 0) continue;
      const off = k * n;
      for (let i = 0; i < n; i++) tmp[i] += ck * dirs[off + i];
    }
    for (let j = 0; j < m; j++) {
      const v = indices[j] * 3;
      out[v] = tmp[j * 3];
      out[v + 1] = tmp[j * 3 + 1];
      out[v + 2] = tmp[j * 3 + 2];
    }
    return out;
  }

  joints(c) {
    const n = this.jointTemplate.length;
    const out = Float64Array.from(this.jointTemplate);
    for (let k = 0; k < this.K; k++) {
      const ck = c[k];
      if (ck === 0) continue;
      for (let i = 0; i < n; i++) out[i] += ck * this.jointDirs[k * n + i];
    }
    return out;
  }

  /** Contract a per-vertex gradient g (V*3) with every direction: returns Float64Array(K). */
  contract(g) {
    const n = this.template.length;
    const out = new Float64Array(this.K);
    for (let k = 0; k < this.K; k++) {
      const d = this.dirs.subarray(k * n, (k + 1) * n);
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let i = 0;
      for (; i + 3 < n; i += 4) {
        s0 += g[i] * d[i];
        s1 += g[i + 1] * d[i + 1];
        s2 += g[i + 2] * d[i + 2];
        s3 += g[i + 3] * d[i + 3];
      }
      for (; i < n; i++) s0 += g[i] * d[i];
      out[k] = s0 + s1 + s2 + s3;
    }
    return out;
  }
}
