// Web Worker: owns the body models and runs fits off the UI thread.

import { Anny } from "./anny.js";
import { fitAnny, fitSmplx } from "./session.js";
import { loadSmplx } from "./smplx.js";

const state = { anny: null, smplx: {} };

const handlers = {
  async initAnny({ baseUrl }) {
    state.anny = await Anny.load(baseUrl);
    const faces = Uint32Array.from(state.anny.body.faces);
    return { manifest: state.anny.manifest, faces };
  },
  async initSmplx({ sex, bytes }) {
    state.smplx[sex] = loadSmplx(bytes);
    return { sex, faces: Uint32Array.from(state.smplx[sex].body.faces) };
  },
  fit({ model, sex, targets, childYears }) {
    if (model === "anny") return fitAnny(state.anny, { sex, targets, childYears });
    const s = state.smplx[sex];
    if (!s) throw new Error(`SMPL-X ${sex ? "female" : "male"} model not loaded`);
    return fitSmplx(s, { sex, targets });
  },
};

self.onmessage = async ({ data: { id, type, payload } }) => {
  try {
    const result = await handlers[type](payload);
    const transfer = [result?.positions?.buffer, result?.faces?.buffer].filter(Boolean);
    self.postMessage({ id, result }, transfer);
  } catch (err) {
    self.postMessage({ id, error: err.message ?? String(err) });
  }
};
