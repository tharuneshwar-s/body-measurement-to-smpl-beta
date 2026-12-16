import PropTypes from "prop-types";
import { LABELS, fmt, fmtError, toDisplay, unitOf } from "../lib/measurements";

/** Per-measurement results table (rows from lib/results.js buildRows). */
export default function ResultsPanel({ rows, units, onHover, highlight, calibrated }) {
  return (
    <div>
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs uppercase tracking-wide text-slate-500">
            <th className="py-1 font-medium">Measurement</th>
            <th className="py-1 text-right font-medium">Value</th>
            <th className="py-1 pl-3 font-medium">Source</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.m} onMouseEnter={() => onHover(r.m)} onMouseLeave={() => onHover(null)}
              className={`border-t border-slate-100 ${highlight === r.m ? "bg-orange-50" : ""}`}>
              <td className="py-1 pr-2 text-slate-700">{LABELS[r.m]}</td>
              <td className="whitespace-nowrap py-1 text-right tabular-nums">
                {fmt(toDisplay(r.m, r.value, units))} <span className="text-xs text-slate-500">{unitOf(r.m, units)}</span>
              </td>
              <td className="py-1 pl-3 text-xs">
                {r.given ? (
                  <span className="text-emerald-700" title="Distance between the fitted body and your entry">
                    entered · fit off by {fmtError(r.m, Math.abs(r.error), units)}
                  </span>
                ) : (
                  <span className="text-slate-500" title={calibrated
                    ? "Estimated from the body; typical error measured on held-out ANSUR II people with the same inputs"
                    : "Measured on the body; no tape-measure calibration in this mode"}>
                    estimated{r.expected != null && <> · typically ±{fmtError(r.m, r.expected, units)}</>}
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

ResultsPanel.propTypes = {
  rows: PropTypes.arrayOf(PropTypes.object).isRequired,
  units: PropTypes.oneOf(["metric", "imperial"]).isRequired,
  onHover: PropTypes.func.isRequired,
  highlight: PropTypes.string,
  calibrated: PropTypes.bool,
};
