// 17 body measurements on a LinearBody (port of research/bodybench/web.py WebMeasurer).
// Lengths/circumferences in cm, weight in kg. Circumference = perimeter of the convex hull of the
// cross-section of a body part with a plane through landmark(s), normal along two joints.

import { convexHull } from "./linalg.js";

export const MEASUREMENTS = [
  "height", "head", "neck", "shoulder_crotch", "chest", "waist", "hip", "wrist", "bicep",
  "forearm", "arm", "inside_leg", "thigh", "calf", "ankle", "shoulder_breadth", "weight",
];
export const IDX = Object.fromEntries(MEASUREMENTS.map((m, i) => [m, i]));
export const WEIGHT = IDX.weight;

export class Measurer {
  /**
   * @param {import("./body.js").LinearBody} body
   * @param {object} defs { landmarks: {name:{v,w}}, lengths: {name:[a[],b[]]},
   *                        circumferences: {name:{landmarks, edges: TypedArray(E*2), normal:[ja, jb]}} }
   * @param {number[]} density kg/m^3 per sex [male, female]
   */
  constructor(body, defs, density) {
    this.body = body;
    this.landmarks = defs.landmarks;
    this.lengths = defs.lengths;
    this.circ = defs.circumferences;
    this.density = density;
    const used = new Set();
    for (const c of Object.values(this.circ)) for (const v of c.edges) used.add(v);
    for (const l of Object.values(this.landmarks)) for (const v of l.v) used.add(v);
    body.setSubset(Uint32Array.from([...used].sort((a, b) => a - b)));
    this.scratch = new Float32Array(body.template.length);
    this.grad = new Float32Array(body.template.length);
  }

  point(v, names, out = [0, 0, 0]) {
    out[0] = out[1] = out[2] = 0;
    for (const name of names) {
      const { v: ids, w } = this.landmarks[name];
      for (let i = 0; i < ids.length; i++) {
        const o = ids[i] * 3;
        out[0] += w[i] * v[o];
        out[1] += w[i] * v[o + 1];
        out[2] += w[i] * v[o + 2];
      }
    }
    out[0] /= names.length;
    out[1] /= names.length;
    out[2] /= names.length;
    return out;
  }

  /** Cross-section of one circumference: perimeter (m) and, if `withLoop`, the hull as 3-D points. */
  section(v, joints, name, withLoop = false) {
    const c = this.circ[name];
    const o = this.point(v, c.landmarks);
    const [ja, jb] = c.normal;
    let nx = joints[ja * 3] - joints[jb * 3];
    let ny = joints[ja * 3 + 1] - joints[jb * 3 + 1];
    let nz = joints[ja * 3 + 2] - joints[jb * 3 + 2];
    const nl = Math.hypot(nx, ny, nz);
    nx /= nl; ny /= nl; nz /= nl;
    // In-plane basis, as in the Python reference.
    const [hx, hy, hz] = Math.abs(nx) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    let ux = ny * hz - nz * hy, uy = nz * hx - nx * hz, uz = nx * hy - ny * hx;
    const ul = Math.hypot(ux, uy, uz);
    ux /= ul; uy /= ul; uz /= ul;
    const wx = ny * uz - nz * uy, wy = nz * ux - nx * uz, wz = nx * uy - ny * ux;

    const e = c.edges;
    const ne = e.length / 2;
    const xs = new Float64Array(ne);
    const ys = new Float64Array(ne);
    let n = 0;
    for (let i = 0; i < ne; i++) {
      const a = e[2 * i] * 3;
      const b = e[2 * i + 1] * 3;
      const da = (v[a] - o[0]) * nx + (v[a + 1] - o[1]) * ny + (v[a + 2] - o[2]) * nz;
      const db = (v[b] - o[0]) * nx + (v[b + 1] - o[1]) * ny + (v[b + 2] - o[2]) * nz;
      if ((da >= 0) === (db >= 0)) continue;
      const t = da / (da - db);
      const px = v[a] + t * (v[b] - v[a]) - o[0];
      const py = v[a + 1] + t * (v[b + 1] - v[a + 1]) - o[1];
      const pz = v[a + 2] + t * (v[b + 2] - v[a + 2]) - o[2];
      xs[n] = px * ux + py * uy + pz * uz;
      ys[n] = px * wx + py * wy + pz * wz;
      n++;
    }
    const { perimeter, hull } = convexHull(xs, ys, n);
    if (!withLoop) return { perimeter };
    const loop = new Float32Array(hull.length * 3);
    hull.forEach((h, i) => {
      loop[i * 3] = o[0] + xs[h] * ux + ys[h] * wx;
      loop[i * 3 + 1] = o[1] + xs[h] * uy + ys[h] * wy;
      loop[i * 3 + 2] = o[2] + xs[h] * uz + ys[h] * wz;
    });
    return { perimeter, loop };
  }

  /** All measurements except weight into `out`; reads only subset vertices of v. */
  geometry(v, joints, out, loops = null) {
    const p = [0, 0, 0];
    const q = [0, 0, 0];
    for (const [name, [a, b]] of Object.entries(this.lengths)) {
      this.point(v, a, p);
      this.point(v, b, q);
      out[IDX[name]] = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) * 100;
      if (loops) loops[name] = Float32Array.from([...p, ...q]);
    }
    for (const name of Object.keys(this.circ)) {
      const s = this.section(v, joints, name, Boolean(loops));
      out[IDX[name]] = s.perimeter * 100;
      if (loops) loops[name] = s.loop;
    }
  }

  volume(v) {
    const f = this.body.faces;
    let s = 0;
    for (let i = 0; i < f.length; i += 3) {
      const a = f[i] * 3, b = f[i + 1] * 3, c = f[i + 2] * 3;
      // (v0 × v1) · v2
      s += (v[a + 1] * v[b + 2] - v[a + 2] * v[b + 1]) * v[c]
        + (v[a + 2] * v[b] - v[a] * v[b + 2]) * v[c + 1]
        + (v[a] * v[b + 1] - v[a + 1] * v[b]) * v[c + 2];
    }
    return s / 6;
  }

  /** Full measurement; returns { m: Float64Array(17), v } (v = decoded vertices, `verts` or scratch). */
  measure(c, sex, { loops = null, verts = null } = {}) {
    const v = this.body.vertices(c, verts ?? this.scratch);
    const out = new Float64Array(MEASUREMENTS.length);
    this.geometry(v, this.body.joints(c), out, loops);
    out[WEIGHT] = Math.abs(this.volume(v)) * this.density[sex];
    return { m: out, v };
  }

  /** Non-weight measurements from a partial decode (weight left NaN). */
  measurePartial(c) {
    const v = this.body.verticesPartial(c, this.scratch);
    const out = new Float64Array(MEASUREMENTS.length);
    this.geometry(v, this.body.joints(c), out);
    out[WEIGHT] = NaN;
    return out;
  }

  /** Weight gradient w.r.t. the body coefficients (analytic), from already decoded vertices v. */
  weightGrad(v, sex) {
    const f = this.body.faces;
    const g = this.grad;
    g.fill(0);
    let s = 0;
    const add = (o, x, y, z) => { g[o] += x; g[o + 1] += y; g[o + 2] += z; };
    for (let i = 0; i < f.length; i += 3) {
      const a = f[i] * 3, b = f[i + 1] * 3, c3 = f[i + 2] * 3;
      const ax = v[a], ay = v[a + 1], az = v[a + 2];
      const bx = v[b], by = v[b + 1], bz = v[b + 2];
      const cx = v[c3], cy = v[c3 + 1], cz = v[c3 + 2];
      const abx = ay * bz - az * by, aby = az * bx - ax * bz, abz = ax * by - ay * bx;
      s += abx * cx + aby * cy + abz * cz;
      add(a, by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx);   // v1 × v2
      add(b, cy * az - cz * ay, cz * ax - cx * az, cx * ay - cy * ax);   // v2 × v0
      add(c3, abx, aby, abz);                                             // v0 × v1
    }
    const scale = (Math.sign(s) * this.density[sex]) / 6;
    for (let i = 0; i < g.length; i++) g[i] *= scale;
    return this.body.contract(g);
  }
}
