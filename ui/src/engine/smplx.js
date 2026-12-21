// Optional SMPL-X mode. SMPL-X files are licensed by MPI-IS and cannot be redistributed, so they are
// never shipped: the user loads their own SMPLX_{MALE,FEMALE}.npz (file picker, or the local server's
// /smplx/ folder). Everything below is derived in the browser from those files plus the
// SMPL-Anthropometry definitions (MIT): landmark vertex ids, and body parts from the npz's own
// skinning weights.

import { unzipSync } from "fflate";
import { LinearBody } from "./body.js";
import { Measurer } from "./measure.js";

export const N_BETAS = 10;
// Research density calibration for SMPL-X β10 on ANSUR II (research/results/density.json).
export const SMPLX_DENSITY = [978.87, 944.97];
// Prior equivalent to the research fit (0.03 · ½|β|²).
export const SMPLX_PRIOR = 0.015;

// SMPL-Anthropometry SMPLX_LANDMARK_INDICES (MIT).
const LM = {
  HEAD_TOP: 8976, HEAD_LEFT_TEMPLE: 1980, NECK_ADAM_APPLE: 8940, LEFT_HEEL: 8847, RIGHT_HEEL: 8635,
  LEFT_NIPPLE: 3572, RIGHT_NIPPLE: 8340, SHOULDER_TOP: 5616, INSEAM_POINT: 5601, BELLY_BUTTON: 5939,
  BACK_BELLY_BUTTON: 5941, PUBIC_BONE: 5949, RIGHT_WRIST: 7449, RIGHT_BICEP: 6788, RIGHT_FOREARM: 7266,
  LEFT_SHOULDER: 4442, RIGHT_SHOULDER: 7218, LOW_LEFT_HIP: 4112, LEFT_THIGH: 3577, LEFT_CALF: 3732,
  LEFT_ANKLE: 5880,
};
// SMPL-X joints used for plane normals: pelvis, spine1, spine3, right shoulder/elbow/wrist.
const JOINTS = [0, 3, 9, 17, 19, 21];
const J = { pelvis: 0, spine1: 1, spine3: 2, right_shoulder: 3, right_elbow: 4, right_wrist: 5 };
// Body part -> SMPL-X joints whose dominant-weight vertices form it.
const PART2J = {
  head: [15, 22, 23, 24], neck: [12], spine: [3], spine1: [6], spine2: [9], hips: [0], leftUpLeg: [1],
  leftLeg: [4], rightArm: [17], rightForeArm: [19], rightHand: [21, ...Array.from({ length: 15 }, (_, i) => 40 + i)],
};
const LENGTHS = {
  height: [["HEAD_TOP"], ["LEFT_HEEL", "RIGHT_HEEL"]],
  shoulder_crotch: [["SHOULDER_TOP"], ["INSEAM_POINT"]],
  arm: [["RIGHT_SHOULDER"], ["RIGHT_WRIST"]],
  inside_leg: [["LOW_LEFT_HIP"], ["LEFT_ANKLE"]],
  shoulder_breadth: [["LEFT_SHOULDER"], ["RIGHT_SHOULDER"]],
};
const CIRCUMFERENCES = {
  head: [["HEAD_LEFT_TEMPLE"], ["pelvis", "spine3"], ["head"]],
  neck: [["NECK_ADAM_APPLE"], ["spine1", "spine3"], ["neck"]],
  chest: [["LEFT_NIPPLE", "RIGHT_NIPPLE"], ["pelvis", "spine3"], ["spine1", "spine2"]],
  waist: [["BELLY_BUTTON", "BACK_BELLY_BUTTON"], ["pelvis", "spine3"], ["hips", "spine"]],
  hip: [["PUBIC_BONE"], ["pelvis", "spine3"], ["hips"]],
  wrist: [["RIGHT_WRIST"], ["right_wrist", "right_elbow"], ["rightHand", "rightForeArm"]],
  bicep: [["RIGHT_BICEP"], ["right_shoulder", "right_elbow"], ["rightArm"]],
  forearm: [["RIGHT_FOREARM"], ["right_elbow", "right_wrist"], ["rightForeArm"]],
  thigh: [["LEFT_THIGH"], ["pelvis", "spine3"], ["leftUpLeg"]],
  calf: [["LEFT_CALF"], ["pelvis", "spine3"], ["leftLeg"]],
  ankle: [["LEFT_ANKLE"], ["pelvis", "spine3"], ["leftLeg"]],
};
const NEEDED = ["v_template.npy", "shapedirs.npy", "f.npy", "J_regressor.npy", "weights.npy"];

/** Reorder a Fortran-order (column-major) array of `shape` into C order. */
function fortranToC(src, shape) {
  const n = src.length;
  const out = new src.constructor(n);
  const d = shape.length;
  const fStride = new Array(d);
  fStride[0] = 1;
  for (let k = 1; k < d; k++) fStride[k] = fStride[k - 1] * shape[k - 1];
  const idx = new Array(d).fill(0);
  for (let c = 0; c < n; c++) {
    let f = 0;
    for (let k = 0; k < d; k++) f += idx[k] * fStride[k];
    out[c] = src[f];
    for (let k = d - 1; k >= 0; k--) {          // advance the C-order multi-index
      if (++idx[k] < shape[k]) break;
      idx[k] = 0;
    }
  }
  return out;
}

/** Parse a .npy file (little-endian; C or Fortran order, returned in C order). */
export function parseNpy(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const major = bytes[6];
  const headerLen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const start = major === 1 ? 10 : 12;
  const header = new TextDecoder().decode(bytes.subarray(start, start + headerLen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  const T = { "<f4": Float32Array, "<f8": Float64Array, "<i8": BigInt64Array, "<u4": Uint32Array, "<i4": Int32Array,
    "|u1": Uint8Array }[descr];
  if (!T) throw new Error(`unsupported dtype ${descr}`);
  const off = start + headerLen;
  const n = shape.reduce((a, b) => a * b, 1);
  const raw = bytes.slice(off, off + n * T.BYTES_PER_ELEMENT);           // copy -> aligned
  const data = new T(raw.buffer);
  return { data: fortran && shape.length > 1 ? fortranToC(data, shape) : data, shape };
}

/** Build the SMPL-X LinearBody + Measurer for one gender from the bytes of SMPLX_<GENDER>.npz. */
export function loadSmplx(npzBytes) {
  const files = unzipSync(new Uint8Array(npzBytes), { filter: (f) => NEEDED.includes(f.name) });
  for (const name of NEEDED) if (!files[name]) throw new Error(`${name} missing: is this an SMPL-X .npz?`);
  const arr = Object.fromEntries(NEEDED.map((n) => [n.replace(".npy", ""), parseNpy(files[n])]));
  const V = arr.v_template.shape[0];
  if (V !== 10475) throw new Error(`expected 10475 SMPL-X vertices, got ${V}`);
  const template = Float32Array.from(arr.v_template.data);
  const [, , nAll] = arr.shapedirs.shape;
  const sd = arr.shapedirs.data;                                          // (V,3,nAll)
  const dirs = new Float32Array(N_BETAS * V * 3);
  for (let k = 0; k < N_BETAS; k++) {
    for (let i = 0; i < V * 3; i++) dirs[k * V * 3 + i] = sd[i * nAll + k];
  }
  const faces = Uint32Array.from(arr.f.data, Number);
  const jreg = arr.J_regressor.data;                                      // (55,V)
  const jointTemplate = new Float64Array(JOINTS.length * 3);
  const jointDirs = new Float64Array(N_BETAS * JOINTS.length * 3);
  JOINTS.forEach((j, ji) => {
    for (let v = 0; v < V; v++) {
      const w = jreg[j * V + v];
      if (w === 0) continue;
      for (let a = 0; a < 3; a++) {
        jointTemplate[ji * 3 + a] += w * template[v * 3 + a];
        for (let k = 0; k < N_BETAS; k++) jointDirs[(k * JOINTS.length + ji) * 3 + a] += w * dirs[k * V * 3 + v * 3 + a];
      }
    }
  });
  const body = new LinearBody({ template, dirs, faces, jointTemplate, jointDirs });

  // Dominant skinning joint per vertex -> body-part edges ("any vertex of the face" rule).
  const [, nJ] = arr.weights.shape;
  const W = arr.weights.data;
  const dom = new Int32Array(V);
  for (let v = 0; v < V; v++) {
    let best = 0;
    for (let j = 1; j < nJ; j++) if (W[v * nJ + j] > W[v * nJ + best]) best = j;
    dom[v] = best;
  }
  const circumferences = {};
  for (const [name, [landmarks, [ja, jb], parts]] of Object.entries(CIRCUMFERENCES)) {
    const joints = new Set(parts.flatMap((p) => PART2J[p]));
    const edges = new Set();
    for (let i = 0; i < faces.length; i += 3) {
      const tri = [faces[i], faces[i + 1], faces[i + 2]];
      if (!tri.some((v) => joints.has(dom[v]))) continue;
      for (const [a, b] of [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]]) {
        edges.add(a < b ? a * V + b : b * V + a);
      }
    }
    const e = new Uint32Array(edges.size * 2);
    let i = 0;
    for (const key of edges) { e[i++] = Math.floor(key / V); e[i++] = key % V; }
    circumferences[name] = { landmarks, edges: e, normal: [J[ja], J[jb]] };
  }
  const landmarks = Object.fromEntries(Object.entries(LM).map(([n, v]) => [n, { v: [v], w: [1] }]));
  const measurer = new Measurer(body, { landmarks, lengths: LENGTHS, circumferences }, SMPLX_DENSITY);
  return { body, measurer };
}
