// Measurement metadata, units, calibration and CDC percentiles for the UI.

export const MEASUREMENTS = [
  "height", "head", "neck", "shoulder_crotch", "chest", "waist", "hip", "wrist", "bicep",
  "forearm", "arm", "inside_leg", "thigh", "calf", "ankle", "shoulder_breadth", "weight",
];

export const LABELS = {
  height: "Height", head: "Head circumference", neck: "Neck circumference",
  shoulder_crotch: "Shoulder to crotch", chest: "Chest circumference", waist: "Waist circumference",
  hip: "Hip circumference", wrist: "Wrist circumference", bicep: "Bicep circumference",
  forearm: "Forearm circumference", arm: "Arm length", inside_leg: "Inside leg",
  thigh: "Thigh circumference", calf: "Calf circumference", ankle: "Ankle circumference",
  shoulder_breadth: "Shoulder breadth", weight: "Weight",
};

export const HINTS = {
  height: "Standing, without shoes.",
  weight: "Body weight.",
  waist: "Around the belly button, relaxed.",
  chest: "Around the chest at nipple height.",
  hip: "Around the hips at the level of the crotch.",
  head: "Around the forehead, above the ears.",
  neck: "Around the neck at the Adam's apple.",
  shoulder_crotch: "From the top of the shoulder to the crotch.",
  wrist: "Around the wrist bone.",
  bicep: "Around the relaxed upper arm, midway.",
  forearm: "Around the forearm just below the elbow.",
  arm: "From the shoulder tip to the wrist, arm straight.",
  inside_leg: "From the crotch to the ankle bone.",
  thigh: "Around the upper thigh.",
  calf: "Around the widest part of the calf.",
  ankle: "Around the ankle.",
  shoulder_breadth: "Straight across, shoulder tip to shoulder tip.",
};

export const PRIMARY = ["height", "weight"];
export const SUGGESTED = ["waist", "chest", "hip"];
export const OTHERS = MEASUREMENTS.filter((m) => !PRIMARY.includes(m) && !SUGGESTED.includes(m));

/** Slider ranges (cm / kg): ANSUR II adults' 0–100th percentile widened down to 2-year-olds. */
export const RANGES = {
  height: [80, 210], head: [44, 66], neck: [20, 55], shoulder_crotch: [30, 80], chest: [45, 150],
  waist: [40, 145], hip: [45, 140], wrist: [10, 24], bicep: [14, 52], forearm: [14, 42], arm: [25, 75],
  inside_leg: [30, 100], thigh: [25, 90], calf: [18, 55], ankle: [12, 32], shoulder_breadth: [20, 52],
  weight: [10, 160],
};

const CM_PER_IN = 2.54;
const KG_PER_LB = 0.45359237;

export const isWeight = (m) => m === "weight";

/** Display unit for a measurement in a unit system ("metric" | "imperial"). */
export const unitOf = (m, system) => (isWeight(m) ? (system === "metric" ? "kg" : "lb") : (system === "metric" ? "cm" : "in"));

/** Internal (cm / kg) -> display units. */
export const toDisplay = (m, x, system) => {
  if (system === "metric") return x;
  return isWeight(m) ? x / KG_PER_LB : x / CM_PER_IN;
};

/** Display units -> internal (cm / kg). */
export const fromDisplay = (m, x, system) => {
  if (system === "metric") return x;
  return isWeight(m) ? x * KG_PER_LB : x * CM_PER_IN;
};

export const fmt = (x, digits = 1) => (Number.isFinite(x) ? x.toFixed(digits) : "–");

/** Fit/estimate error in display units: mm or in for lengths (cm in), kg or lb for weight. */
export const fmtError = (m, cmOrKg, system) => {
  if (!Number.isFinite(cmOrKg)) return "–";
  if (isWeight(m)) return system === "metric" ? `${cmOrKg.toFixed(1)} kg` : `${(cmOrKg / KG_PER_LB).toFixed(1)} lb`;
  return system === "metric" ? `${(cmOrKg * 10).toFixed(0)} mm` : `${(cmOrKg / CM_PER_IN).toFixed(2)} in`;
};

/** Which calibration (input subset) of the research evaluation matches what the user entered. */
export function calibrationSubset(given) {
  if (given.has("chest") && given.has("hip")) return "+chest+hip";
  if (given.has("waist")) return "+waist";
  return "height+weight";
}

// ----- CDC 2000 growth charts (LMS method) -----

const erf = (x) => {
  // Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7)
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
    * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
};

function lmsAt(table, years) {
  const months = years * 12;
  const { agemos, L, M, S } = table;
  let i = 1;
  while (i < agemos.length - 1 && agemos[i] < months) i++;
  const t = Math.min(Math.max((months - agemos[i - 1]) / (agemos[i] - agemos[i - 1]), 0), 1);
  const lerp = (arr) => arr[i - 1] + t * (arr[i] - arr[i - 1]);
  return { L: lerp(L), M: lerp(M), S: lerp(S) };
}

/** CDC median for `quantity` ("height" | "weight") at age (years) and sex (0 boy, 1 girl). */
export function cdcMedian(cdc, quantity, years, sex) {
  return lmsAt(cdc[quantity][sex ? "girls" : "boys"], years).M;
}

/** CDC percentile (0–100) of value x. */
export function cdcPercentile(cdc, quantity, years, sex, x) {
  const { L, M, S } = lmsAt(cdc[quantity][sex ? "girls" : "boys"], years);
  const z = Math.abs(L) < 1e-6 ? Math.log(x / M) / S : ((x / M) ** L - 1) / (L * S);
  return 50 * (1 + erf(z / Math.SQRT2));
}
