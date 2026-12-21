"""Write the browser bundle (ui/public/models/anny.bin + anny.json) and JS parity fixtures.

Everything in the bundle comes from Anny (Apache-2.0 code, CC0 assets), CDC growth charts (public
domain), and numbers learned in this repo (MLP weights, calibration, density, expected errors).
No SMPL-X data is written.

Two stages (driven by build_web.py, because the evaluation runs the shipped JS engine on this bundle):
  export_web.py base   -> bundle with density / MLP; fit prior and calibration not yet measured
  export_web.py final  -> same bundle + prior, calibration and expected errors from results/web_eval.json

Inputs: data/web/anny_web.{npz,json} (web_check.py), data/web/density.json (evaluate.mjs density),
data/web/mlp_adult.pt (web_prepare.py mlp), results/web_eval.json (evaluate.mjs eval, final stage only),
data/cdc/*.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import data, mlp, web  # noqa: E402
from bodybench.measure import IDX, MEASUREMENTS  # noqa: E402
from bodybench.paths import DATA, RESEARCH, RESULTS  # noqa: E402

UI = RESEARCH.parent / "ui"
OUT = UI / "public" / "models"
FIXTURES = UI / "src" / "engine" / "fixtures"


class Packer:
    def __init__(self):
        self.parts, self.layout, self.offset = [], {}, 0

    def add(self, name, arr, dtype):
        a = np.ascontiguousarray(arr, dtype=dtype)
        pad = (-self.offset) % 8
        if pad:
            self.parts.append(b"\0" * pad)
            self.offset += pad
        self.layout[name] = {"offset": self.offset, "dtype": np.dtype(dtype).name, "shape": list(a.shape)}
        self.parts.append(a.tobytes())
        self.offset += a.nbytes

    def bytes(self):
        return b"".join(self.parts)


def child_priors():
    """Anny's own age-conditioned slider means (boys/girls) and the years -> age-slider mapping."""
    import anny
    from anny.shape_distribution import SimpleShapeDistribution

    model = anny.Anny().to(dtype=torch.float64)
    dist = SimpleShapeDistribution(model)
    years = np.round(np.arange(2.0, 20.01, 0.5), 2)
    age = dist.morphological_age_mapping.morphological_to_anny_age(torch.tensor(years, dtype=torch.float64))
    out = {"years": years.tolist(), "age_slider": age.numpy().tolist(), "boys": {}, "girls": {}}
    for sex, prefix in (("boys", "boys"), ("girls", "girls")):
        for k in ("height", "weight", "muscle", "proportions"):
            a, b = getattr(dist, f"{prefix}_conditional_{k}_distribution").get_distribution_params(age)
            out[sex][k] = (a / (a + b)).numpy().tolist()
    adult = dist.morphological_age_mapping.morphological_to_anny_age(torch.tensor([30.0], dtype=torch.float64))
    out["adult_age_slider_30y"] = float(adult[0])
    return out


def cdc_tables():
    out = {}
    for name, fname in (("height", "statage.csv"), ("weight", "wtage.csv")):
        df = pd.read_csv(DATA / "cdc" / fname)
        df = df[pd.to_numeric(df["Sex"], errors="coerce").notna()].astype(float)
        out[name] = {}
        for sex, key in ((1, "boys"), (2, "girls")):
            s = df[df.Sex == sex]
            out[name][key] = {"agemos": s.Agemos.round(1).tolist(), "L": s.L.round(6).tolist(),
                              "M": s.M.round(4).tolist(), "S": s.S.round(6).tolist()}
    return out


FIT = {"prior": 0.03, "iters": 30, "tol": 1e-6, "adult_age_slider": 0.8}


def main(stage: str):
    npz = DATA / "web" / "anny_web.npz"
    rt = web.WebAnny(npz)
    d = np.load(npz)
    defs = rt.defs
    density = json.loads((DATA / "web" / "density.json").read_text())["density"]
    fit_cfg = dict(FIT)
    calibration, expected = {}, {}
    if stage == "final":
        ev = json.loads((RESULTS / "web_eval.json").read_text())
        assert ev["density"] == density, "web_eval.json was computed with another density"
        fit_cfg["prior"] = ev["prior"]
        calibration, expected = ev["calibration"], ev["expected_error"]
    me = web.WebMeasurer(rt, tuple(density))

    # Only the bones that define plane normals are needed at runtime.
    used_bones = sorted({b for c in defs["circumferences"].values() for b in c["normal"]},
                        key=defs["bone_labels"].index)
    bone_idx = [defs["bone_labels"].index(b) for b in used_bones]

    p = Packer()
    p.add("template", d["template"], np.float32)
    p.add("blendshapes", d["blendshapes"], np.float16)
    p.add("faces", d["faces"], np.uint16)
    p.add("projection", d["projection"], np.float32)
    p.add("variation_mask", d["variation_mask"], np.uint8)
    p.add("bone_heads", d["bone_heads"][bone_idx], np.float32)
    p.add("bone_blendshapes", d["bone_blendshapes"][:, bone_idx], np.float32)
    circ = {}
    for name, c in defs["circumferences"].items():
        p.add(f"edges_{name}", np.array(c["edges"]), np.uint16)
        circ[name] = {"landmarks": c["landmarks"], "normal": [used_bones.index(b) for b in c["normal"]]}

    # Masked MLP (adult initial guess).
    state = torch.load(DATA / "web" / "mlp_adult.pt", map_location="cpu")
    layers = []
    for i in (0, 2, 4, 6):
        w, b = state[f"net.{i}.weight"].numpy(), state[f"net.{i}.bias"].numpy()
        p.add(f"mlp_w{i}", w.T, np.float32)                     # (in, out)
        p.add(f"mlp_b{i}", b, np.float32)
        layers.append({"w": f"mlp_w{i}", "b": f"mlp_b{i}"})
    for k in ("meas_mean", "meas_std", "z_mean", "z_std"):
        p.add(f"mlp_{k}", state[k].numpy(), np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "anny.bin").write_bytes(p.bytes())
    manifest = {
        "version": 1,
        "licence": "Anny: Apache-2.0 code, CC0 assets (NAVER). CDC growth charts: public domain.",
        "layout": p.layout,
        "phenotypes": web.PHENOTYPES,
        "variation_groups": defs["variation_groups"],
        "anchors": {f: d[f"anchors_{f}"].tolist() for f in web.FEATURES},
        "extrapolate": defs["extrapolate"],
        "measurements": MEASUREMENTS,
        "landmarks": defs["landmarks"],
        "lengths": defs["lengths"],
        "circumferences": circ,
        "bones": used_bones,
        "density": density,
        "fit": fit_cfg,
        "mlp": {"layers": layers, "hidden_activation": "silu"},
        # Per input subset: tape-measure calibration [a, b] (truth ≈ a + b·mesh) and the mean error
        # (mm; kg for weight) on held-out ANSUR II people. Both from results/web_eval.json.
        "calibration": calibration,
        "expected_error": expected,
        "children": child_priors(),
        "cdc": cdc_tables(),
    }
    (OUT / "anny.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print("bundle MB:", round(p.offset / 2**20, 2), "manifest KB:", round((OUT / "anny.json").stat().st_size / 1024))

    # Parity fixtures for the JS engine (full-precision Python reference).
    rng = np.random.default_rng(0)
    phenos = rng.uniform(0.05, 0.95, (8, 6))
    shapes = []
    for i, ph in enumerate(phenos):
        c = rt.coeffs(ph)
        shapes.append({"pheno": ph.tolist(), "sex": i % 2, "coeffs_head": c[:8].tolist(),
                       "measurements": me.measure(c, i % 2).tolist(),
                       "vertex_0": rt.vertices(c)[0].tolist(), "vertex_5000": rt.vertices(c)[5000].tolist()})
    net = mlp.MaskedMLP(6, np.zeros(17), np.ones(17), np.zeros(6), np.ones(6))
    net.load_state_dict(state)
    net.eval()
    # A real adult (first female ANSUR II test subject) with height, weight and waist given.
    ansur = data.load_ansur()
    subj = ansur[(ansur.split == "test") & (ansur.sex == 1)].iloc[0]
    target = subj[MEASUREMENTS].to_numpy(np.float64)
    mask = np.zeros(17, bool)
    mask[[IDX["height"], IDX["weight"], IDX["waist"]]] = True
    z_mlp = mlp.predict(net, target[None].astype(np.float32), mask[None], np.array([1]), device="cpu")[0]
    z0 = z_mlp.astype(np.float64)
    z0[web.PHENOTYPES.index("gender")] = web.logit(1.0)      # the app fixes gender to the chosen sex
    z_fit, m_fit, _ = web.fit(me, target, mask, 1, z0, prior=fit_cfg["prior"], iters=fit_cfg["iters"],
                              tol=fit_cfg["tol"], freeze=(web.PHENOTYPES.index("gender"),))
    FIXTURES.mkdir(parents=True, exist_ok=True)
    test = ansur[ansur.split == "test"].sample(8, random_state=0)
    subjects = [{"sex": int(r.sex), "measurements": [float(r[m]) for m in MEASUREMENTS]} for _, r in test.iterrows()]
    (FIXTURES / "parity.json").write_text(json.dumps({
        "shapes": shapes,
        "subjects": subjects,
        "mlp": {"target": target.tolist(), "mask": mask.tolist(), "sex": 1, "z": z_mlp.tolist()},
        "fit": {"z": z_fit.tolist(), "measurements": m_fit.tolist()},
    }, indent=1))
    print("fixtures written")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "final")
