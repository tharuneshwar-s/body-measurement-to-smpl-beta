import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import BodyView from "./canvas/BodyView";
import MeasurementSlider from "./components/MeasurementSlider";
import ResultsPanel from "./components/ResultsPanel";
import { EngineClient } from "./engine/client";
import { MEASUREMENTS, OTHERS, PRIMARY, SUGGESTED, cdcMedian, cdcPercentile } from "./lib/measurements";
import { buildRows } from "./lib/results";

const MODEL_URL = `${import.meta.env.BASE_URL}models`;
const REPO = "https://github.com/tharuneshwar-s/body-measurement-to-smpl-beta";
const ADULT_DEFAULTS = [{ height: 176, weight: 80 }, { height: 163, weight: 65 }];
const DEBOUNCE_MS = 120;
const emptyValues = () => Object.fromEntries(MEASUREMENTS.map((m) => [m, null]));
const GENDER = ["male", "female"];

export default function App() {
  const engine = useRef(null);
  const view = useRef(null);
  const [status, setStatus] = useState("Loading the Anny body model (12 MB)…");
  const [manifest, setManifest] = useState(null);
  const [annyFaces, setAnnyFaces] = useState(null);
  const [model, setModel] = useState("anny");
  const [smplx, setSmplx] = useState({ available: {}, faces: [null, null], busy: false, error: null });
  const [units, setUnits] = useState("metric");
  const [sex, setSex] = useState(0);
  const [child, setChild] = useState(false);
  const [years, setYears] = useState(8);
  const [values, setValues] = useState(() => ({ ...emptyValues(), ...ADULT_DEFAULTS[0] }));
  const [showMore, setShowMore] = useState(false);
  const [result, setResult] = useState(null);
  const [fitError, setFitError] = useState(null);
  const [showLoops, setShowLoops] = useState(true);
  const [highlight, setHighlight] = useState(null);

  useEffect(() => {
    const client = new EngineClient();
    engine.current = client;
    client.initAnny(MODEL_URL)
      .then(({ manifest: m, faces }) => { setManifest(m); setAnnyFaces(faces); setStatus(null); })
      .catch((e) => setStatus(`Could not load the body model: ${e.message}`));
    fetch("/smplx/index.json")
      .then((r) => (r.ok && r.headers.get("content-type")?.includes("json") ? r.json() : {}))
      .then((available) => setSmplx((s) => ({ ...s, available })))
      .catch(() => {});
    return () => client.terminate();
  }, []);

  const smplxReady = smplx.faces[sex] != null;
  const activeModel = model === "smplx" && smplxReady ? "smplx" : "anny";
  const faces = activeModel === "smplx" ? smplx.faces[sex] : annyFaces;
  const isChild = child && activeModel === "anny";

  // Fit whenever an input changes (debounced; the worker coalesces bursts).
  useEffect(() => {
    if (!manifest || values.height == null || values.weight == null) return undefined;
    const targets = MEASUREMENTS.map((m) => values[m] ?? NaN);
    const timer = setTimeout(() => {
      engine.current.fit({ model: activeModel, sex, targets, childYears: isChild ? years : null })
        .then((r) => { if (!r.stale) { setResult({ ...r, model: activeModel }); setFitError(null); } })
        .catch((e) => setFitError(e.message));
    }, DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [manifest, values, sex, activeModel, isChild, years]);

  const setValue = useCallback((name, v) => setValues((s) => ({ ...s, [name]: v })), []);

  const typicalForChild = useCallback((y, s) => {
    if (!manifest) return;
    setValues({ ...emptyValues(), height: cdcMedian(manifest.cdc, "height", y, s),
      weight: cdcMedian(manifest.cdc, "weight", y, s) });
  }, [manifest]);

  const switchMode = (toChild) => {
    setChild(toChild);
    if (toChild) typicalForChild(years, sex);
    else setValues({ ...emptyValues(), ...ADULT_DEFAULTS[sex] });
  };

  const loadSmplx = async (files) => {
    setSmplx((s) => ({ ...s, busy: true, error: null }));
    try {
      const jobs = [];
      if (files) {
        for (const f of files) {
          const g = /female/i.test(f.name) ? 1 : /male/i.test(f.name) ? 0 : null;
          if (g == null) throw new Error(`${f.name}: name must contain MALE or FEMALE (e.g. SMPLX_FEMALE.npz)`);
          jobs.push([g, f.arrayBuffer()]);
        }
      } else {
        for (const [g, url] of Object.entries(smplx.available)) {
          jobs.push([GENDER.indexOf(g), fetch(url).then((r) => r.arrayBuffer())]);
        }
      }
      for (const [g, bytesP] of jobs) {
        const { faces: f } = await engine.current.initSmplx(g, await bytesP);
        setSmplx((s) => { const next = [...s.faces]; next[g] = f; return { ...s, faces: next }; });
      }
      setModel("smplx");
      setChild(false);
    } catch (e) {
      setSmplx((s) => ({ ...s, error: e.message }));
    } finally {
      setSmplx((s) => ({ ...s, busy: false }));
    }
  };

  const rows = useMemo(() => (result && manifest
    ? buildRows({ result, values, manifest, model: result.model, child: isChild }) : null),
  [result, values, manifest, isChild]);

  const downloadGlb = async () => {
    const glb = await view.current.exportGlb();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([glb], { type: "model/gltf-binary" }));
    a.download = `body-${activeModel}.glb`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const estimates = useMemo(() => Object.fromEntries((rows ?? []).map((r) => [r.m, r.value])), [rows]);
  const slider = (m, required = false) => (
    <MeasurementSlider key={m} name={m} value={values[m]} estimate={estimates[m]} units={units} required={required}
      onChange={setValue} onFocus={setHighlight} />
  );

  const percentile = (q) => (isChild && values[q] != null
    ? Math.round(cdcPercentile(manifest.cdc, q, years, sex, values[q])) : null);
  const localFound = Object.keys(smplx.available).length > 0;

  return (
    <div className="flex h-screen flex-col bg-white text-slate-900">
      <header className="flex flex-wrap items-center gap-4 border-b border-slate-200 px-5 py-3">
        <h1 className="text-lg font-semibold">Body measurements → 3D body</h1>
        <div className="flex rounded border border-slate-300 text-sm" role="group" aria-label="Body model">
          <button type="button" onClick={() => setModel("anny")}
            className={`px-3 py-1 ${activeModel === "anny" ? "bg-slate-900 text-white" : ""}`}>Anny</button>
          <button type="button" disabled={smplx.busy}
            onClick={() => (smplx.faces.some(Boolean) ? setModel("smplx") : localFound ? loadSmplx(null)
              : document.getElementById("smplx-files").click())}
            className={`px-3 py-1 ${activeModel === "smplx" ? "bg-slate-900 text-white" : ""}`}>
            {smplx.busy ? "Loading SMPL-X…" : "SMPL-X"}
          </button>
        </div>
        <input id="smplx-files" type="file" accept=".npz" multiple className="hidden"
          onChange={(e) => e.target.files.length && loadSmplx([...e.target.files])} />
        <div className="flex rounded border border-slate-300 text-sm" role="group" aria-label="Units">
          {[["metric", "cm / kg"], ["imperial", "in / lb"]].map(([u, label]) => (
            <button key={u} type="button" onClick={() => setUnits(u)}
              className={`px-3 py-1 ${units === u ? "bg-slate-900 text-white" : ""}`}>{label}</button>
          ))}
        </div>
        <a className="ml-auto text-sm text-blue-700 hover:underline" href={`${REPO}/blob/main/research/README.md`}
          target="_blank" rel="noreferrer">How accurate is this?</a>
      </header>

      {status && <div className="border-b border-amber-200 bg-amber-50 px-5 py-2 text-sm">{status}</div>}
      {smplx.error && <div className="border-b border-rose-200 bg-rose-50 px-5 py-2 text-sm">{smplx.error}</div>}
      {fitError && <div className="border-b border-rose-200 bg-rose-50 px-5 py-2 text-sm">{fitError}</div>}
      {model === "smplx" && !smplxReady && smplx.faces.some(Boolean) && (
        <div className="border-b border-amber-200 bg-amber-50 px-5 py-2 text-sm">
          SMPL-X {GENDER[sex]} model not loaded; showing Anny. Add SMPLX_{GENDER[sex].toUpperCase()}.npz with the
          SMPL-X button.
        </div>
      )}

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[320px_1fr_380px]">
        <section className="overflow-y-auto border-r border-slate-200 p-4">
          <div className="mb-3 flex gap-2 text-sm">
            {["Male", "Female"].map((label, s) => (
              <button key={label} type="button" onClick={() => {
                setSex(s);
                if (isChild) typicalForChild(years, s);
              }}
              className={`flex-1 rounded border px-2 py-1 ${sex === s ? "border-slate-900 bg-slate-900 text-white" : "border-slate-300"}`}>
                {label}
              </button>
            ))}
          </div>
          <div className="mb-3 flex gap-2 text-sm">
            {[["Adult", false], ["Child (2–17)", true]].map(([label, c]) => (
              <button key={label} type="button" disabled={c && activeModel === "smplx"} onClick={() => switchMode(c)}
                className={`flex-1 rounded border px-2 py-1 disabled:opacity-40 ${isChild === c ? "border-slate-900 bg-slate-900 text-white" : "border-slate-300"}`}>
                {label}
              </button>
            ))}
          </div>
          {isChild && (
            <div className="mb-3 rounded bg-slate-50 p-2 text-sm">
              <label className="flex items-center gap-2">
                <span className="flex-1">Age (years)</span>
                <input type="range" min="2" max="17" step="0.5" value={years} aria-label="Age (years)"
                  className="w-32 accent-slate-900" onChange={(e) => setYears(parseFloat(e.target.value))} />
                <span className="w-8 text-right tabular-nums">{years}</span>
              </label>
              <button type="button" className="mt-1 text-xs text-blue-700 hover:underline"
                onClick={() => typicalForChild(years, sex)}>Use typical height and weight for this age (CDC)</button>
              <p className="mt-1 text-xs text-slate-500">
                Child bodies are approximate: Anny’s children were checked only against CDC height and weight, and
                girls 12+ come out shorter than real growth unless you enter their height.
              </p>
            </div>
          )}

          <h2 className="mt-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Required</h2>
          {PRIMARY.map((m) => (
            <div key={m}>
              {slider(m, true)}
              {percentile(m) != null && (
                <p className="-mt-1 mb-1 text-right text-xs text-slate-500">{percentile(m)}th percentile for age (CDC)</p>
              )}
            </div>
          ))}
          <h2 className="mt-3 text-xs font-semibold uppercase tracking-wide text-slate-500">Recommended</h2>
          {SUGGESTED.map((m) => slider(m))}
          <button type="button" className="mt-3 text-sm text-blue-700 hover:underline" onClick={() => setShowMore((s) => !s)}>
            {showMore ? "Hide other measurements" : `More measurements (${OTHERS.length})`}
          </button>
          {showMore && OTHERS.map((m) => slider(m))}
          <p className="mt-4 text-xs text-slate-500">
            Height and weight alone fix the overall size; adding waist, chest and hip makes the estimates of the other
            measurements more accurate. Tick an optional measurement (or drag it) to use it; unticked sliders follow
            the body’s estimate. Hover a slider to highlight where it is measured.
          </p>
        </section>

        <section className="relative min-h-[420px]">
          <BodyView ref={view} positions={result?.positions ?? null} faces={faces}
            upAxis={(result?.model ?? activeModel) === "anny" ? "z" : "y"} loops={result?.loops ?? null}
            showLoops={showLoops} highlight={highlight} />
          <div className="absolute bottom-3 left-3 flex gap-2 text-sm">
            <button type="button" className="rounded border border-slate-300 bg-white px-3 py-1 shadow-sm"
              onClick={() => setShowLoops((s) => !s)}>{showLoops ? "Hide" : "Show"} measurement lines</button>
            <button type="button" className="rounded border border-slate-300 bg-white px-3 py-1 shadow-sm disabled:opacity-40"
              disabled={!result} onClick={downloadGlb}>Download GLB</button>
          </div>
          {result && (
            <div className="absolute right-3 top-3 rounded bg-white/80 px-2 py-1 text-xs text-slate-500">
              {result.model === "anny" ? "Anny" : "SMPL-X β10"} · fitted in {Math.round(result.ms)} ms
            </div>
          )}
        </section>

        <section className="overflow-y-auto border-l border-slate-200 p-4">
          {rows ? (
            <ResultsPanel rows={rows} units={units} onHover={setHighlight} highlight={highlight}
              calibrated={result.model === "anny" && !isChild} />
          ) : (
            <p className="text-sm text-slate-500">Enter height and weight to see the body.</p>
          )}
          <div className="mt-4 space-y-2 text-xs text-slate-500">
            {result?.model === "anny" && !isChild && (
              <p>
                Estimates are converted to tape-measure conventions with a correction learned on the ANSUR II survey;
                “typically ±” is the mean error on held-out people given the same inputs.
              </p>
            )}
            {result?.model === "smplx" && (
              <p>SMPL-X values are measured on the body as-is (no tape-measure correction, no MLP start).</p>
            )}
            <p>
              Body model: <a className="text-blue-700 hover:underline" href="https://github.com/naver/anny" target="_blank"
                rel="noreferrer">Anny</a> (NAVER, Apache-2.0 / CC0). Everything runs in your browser; nothing is uploaded.
              {" "}SMPL-X files you load stay on your machine.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
