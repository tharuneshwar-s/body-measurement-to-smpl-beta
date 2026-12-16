import { useEffect, useState } from "react";
import PropTypes from "prop-types";
import axios from "axios";
import ThreeCanvas from "./canvas/ThreeCanvas";

const API_URL = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:5000";
const REQUEST_DEBOUNCE_MS = 250;

const LABELS = {
  height: "Height",
  headCircumference: "Head circumference",
  neckCircumference: "Neck circumference",
  shoulderToCrotchHeight: "Shoulder to crotch height",
  chestCircumference: "Chest circumference",
  waistCircumference: "Waist circumference",
  hipCircumference: "Hip circumference",
  wristCircumference: "Wrist circumference",
  bicepCircumference: "Bicep circumference",
  forearmCircumference: "Forearm circumference",
  armLength: "Arm length",
  insideLegHeight: "Inside leg height",
  thighCircumference: "Thigh circumference",
  calfCircumference: "Calf circumference",
  ankleCircumference: "Ankle circumference",
  shoulderBreadth: "Shoulder breadth",
  weight: "Weight",
};

const round1 = (x) => Math.round(x * 10) / 10;

// Slider range = training mean ± 3 standard deviations, so every position stays inside
// the distribution the MLP was trained on.
const toSlider = ({ key, mean, std }) => ({
  key,
  label: LABELS[key] ?? key,
  unit: key === "weight" ? "kg" : "cm",
  min: Math.max(1, Math.floor(mean - 3 * std)),
  max: Math.ceil(mean + 3 * std),
  mean: round1(mean),
});

const base64ToArrayBuffer = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;

const Slider = ({ label, name, unit, min, max, value, onChange }) => (
  <div className="input-group">
    <label htmlFor={name} className="w-48 text-right">{label}</label>
    <input id={name} type="range" min={min} max={max} step={0.5} value={value}
      onChange={(e) => onChange(name, parseFloat(e.target.value))} className="slider" />
    <span className="w-20 tabular-nums">{value.toFixed(1)} {unit}</span>
  </div>
);

Slider.propTypes = {
  label: PropTypes.string.isRequired,
  name: PropTypes.string.isRequired,
  unit: PropTypes.string.isRequired,
  min: PropTypes.number.isRequired,
  max: PropTypes.number.isRequired,
  value: PropTypes.number.isRequired,
  onChange: PropTypes.func.isRequired,
};

function App() {
  const [sliders, setSliders] = useState([]);
  const [genders, setGenders] = useState([]);
  const [gender, setGender] = useState("male");
  const [measurements, setMeasurements] = useState(null);
  const [betas, setBetas] = useState([]);
  const [glb, setGlb] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    axios.get(`${API_URL}/api/meta`)
      .then(({ data }) => {
        const config = data.features.map(toSlider);
        setSliders(config);
        setGenders(data.genders);
        setMeasurements(Object.fromEntries(config.map((s) => [s.key, s.mean])));
      })
      .catch((e) => setError(`Cannot reach the server at ${API_URL}: ${e.message}`));
  }, []);

  useEffect(() => {
    if (!measurements) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      axios.post(`${API_URL}/api/convert-measurements`, { ...measurements, gender }, { signal: controller.signal })
        .then(({ data }) => {
          setBetas(data.predicted_betas);
          setGlb(base64ToArrayBuffer(data.mesh));
          setError(null);
        })
        .catch((e) => {
          if (!axios.isCancel(e)) setError(e.response?.data?.error ?? e.message);
        });
    }, REQUEST_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [measurements, gender]);

  const updateMeasurement = (key, value) => setMeasurements((prev) => ({ ...prev, [key]: value }));

  return (
    <div className="relative h-screen w-full overflow-hidden">
      <div className="absolute inset-0">
        <ThreeCanvas glb={glb} />
      </div>

      <div className="absolute left-0 top-0 z-10 p-5 max-h-full overflow-y-auto">
        <div className="input-group">
          <label htmlFor="gender" className="w-48 text-right">Gender</label>
          <select id="gender" value={gender} onChange={(e) => setGender(e.target.value)}
            className="rounded bg-neutral-800 px-2 py-1">
            {genders.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>
          <span className="w-20" />
        </div>
        {measurements && sliders.map((s) => (
          <Slider key={s.key} name={s.key} label={s.label} unit={s.unit} min={s.min} max={s.max}
            value={measurements[s.key]} onChange={updateMeasurement} />
        ))}
        {error && <p className="mt-3 max-w-md text-red-400">{error}</p>}
      </div>

      <div className="absolute right-0 top-0 z-10 p-5 tabular-nums">
        {betas.map((beta, i) => (
          <div key={i} className="flex justify-between gap-4">
            <span>β{i + 1}</span>
            <span>{beta.toFixed(3)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
