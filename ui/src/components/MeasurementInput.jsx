import { useEffect, useState } from "react";
import PropTypes from "prop-types";
import { HINTS, LABELS, fromDisplay, toDisplay, unitOf } from "../lib/measurements";

/** One measurement field. `value` is internal (cm / kg) or null when not given. */
export default function MeasurementInput({ name, value, units, required, onChange, onFocus }) {
  const shown = value == null ? "" : String(Math.round(toDisplay(name, value, units) * 10) / 10);
  const [text, setText] = useState(shown);
  const [editing, setEditing] = useState(false);
  useEffect(() => {
    if (!editing) setText(shown);
  }, [shown, editing]);

  const commit = (t) => {
    setText(t);
    const x = parseFloat(t);
    if (t.trim() === "") onChange(name, null);
    else if (Number.isFinite(x) && x > 0) onChange(name, fromDisplay(name, x, units));
  };

  return (
    <label className="flex items-center gap-2 py-1" title={HINTS[name]} onMouseEnter={() => onFocus(name)}
      onMouseLeave={() => onFocus(null)}>
      <span className="flex-1 text-sm text-slate-700">
        {LABELS[name]}
        {required && <span className="text-rose-500"> *</span>}
      </span>
      <input
        type="number"
        inputMode="decimal"
        step="0.1"
        min="0"
        className="w-20 rounded border border-slate-300 px-2 py-1 text-right text-sm tabular-nums focus:border-blue-500 focus:outline-none"
        value={text}
        placeholder={required ? "" : "optional"}
        onFocus={() => setEditing(true)}
        onBlur={() => { setEditing(false); setText(shown); }}
        onChange={(e) => commit(e.target.value)}
        aria-label={LABELS[name]}
      />
      <span className="w-6 text-xs text-slate-500">{unitOf(name, units)}</span>
      {!required && (
        <button type="button" className={`w-5 text-slate-400 hover:text-slate-700 ${value == null ? "invisible" : ""}`}
          onClick={() => commit("")} aria-label={`Clear ${LABELS[name]}`}>×</button>
      )}
    </label>
  );
}

MeasurementInput.propTypes = {
  name: PropTypes.string.isRequired,
  value: PropTypes.number,
  units: PropTypes.oneOf(["metric", "imperial"]).isRequired,
  required: PropTypes.bool,
  onChange: PropTypes.func.isRequired,
  onFocus: PropTypes.func.isRequired,
};
