import { MEASUREMENTS, calibrationSubset } from "./measurements";

/**
 * Per-measurement result rows.
 * - Entered measurements: the body's own value and how far the fit is from what was entered.
 * - Estimated measurements (Anny, adults): the body's value mapped to tape-measure conventions with the
 *   calibration learned on ANSUR II, and the typical error measured on held-out people.
 */
export function buildRows({ result, values, manifest, model, child }) {
  const given = new Set(MEASUREMENTS.filter((m) => values[m] != null));
  const calibrated = model === "anny" && !child;
  const subset = calibrationSubset(given);
  const cal = calibrated ? manifest.calibration[subset] ?? {} : {};
  const expected = calibrated ? manifest.expected_error[subset] ?? {} : {};
  return MEASUREMENTS.map((m) => {
    const mesh = result.measurements[m];
    if (given.has(m)) return { m, given: true, value: values[m], mesh, error: mesh - values[m] };
    const [a, b] = cal[m] ?? [0, 1];
    const e = expected[m];
    return { m, given: false, value: a + b * mesh, mesh, expected: e == null ? null : (m === "weight" ? e : e / 10) };
  });
}
