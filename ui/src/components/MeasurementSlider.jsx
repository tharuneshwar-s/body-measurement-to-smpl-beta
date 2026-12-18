import PropTypes from "prop-types";
import { HINTS, LABELS, RANGES, fmt, fromDisplay, toDisplay, unitOf } from "../lib/measurements";

/**
 * One measurement as a slider. `value` is internal (cm / kg) or null when not given.
 * Optional measurements have a checkbox: unchecked, the slider is dimmed and follows the body's
 * estimate; checking it (or dragging the slider) turns the estimate into an input.
 */
export default function MeasurementSlider({ name, value, estimate, units, required, onChange, onFocus }) {
  const [lo, hi] = RANGES[name];
  const min = toDisplay(name, lo, units);
  const max = toDisplay(name, hi, units);
  const step = units === "metric" ? 0.5 : name === "weight" ? 1 : 0.25;
  const given = value != null;
  const shown = given ? value : estimate;
  const display = shown == null ? null : toDisplay(name, shown, units);
  const snap = (x) => Math.round(Math.min(Math.max(x, min), max) / step) * step;

  return (
    <div className={`py-1.5 ${given ? "" : "opacity-60"}`} title={HINTS[name]}
      onMouseEnter={() => onFocus(name)} onMouseLeave={() => onFocus(null)}>
      <div className="flex items-center gap-2 text-sm">
        {required ? (
          <span className="flex-1 text-slate-700">{LABELS[name]}<span className="text-rose-500"> *</span></span>
        ) : (
          <label className="flex flex-1 cursor-pointer items-center gap-2 text-slate-700">
            <input type="checkbox" checked={given} aria-label={`Use ${LABELS[name]}`}
              onChange={(e) => onChange(name, e.target.checked ? fromDisplay(name, snap(display ?? (min + max) / 2), units) : null)} />
            {LABELS[name]}
          </label>
        )}
        <span className="tabular-nums">
          {fmt(display)} <span className="text-xs text-slate-500">{unitOf(name, units)}</span>
        </span>
      </div>
      <input type="range" className="w-full accent-slate-900" aria-label={LABELS[name]}
        min={min} max={max} step={step} value={display == null ? (min + max) / 2 : snap(display)}
        onChange={(e) => onChange(name, fromDisplay(name, parseFloat(e.target.value), units))} />
    </div>
  );
}

MeasurementSlider.propTypes = {
  name: PropTypes.string.isRequired,
  value: PropTypes.number,
  estimate: PropTypes.number,
  units: PropTypes.oneOf(["metric", "imperial"]).isRequired,
  required: PropTypes.bool,
  onChange: PropTypes.func.isRequired,
  onFocus: PropTypes.func.isRequired,
};
