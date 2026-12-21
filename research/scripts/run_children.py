"""Children (Anny only): compare Anny's age-conditioned shape prior and fits with CDC growth charts.

Only height and weight have population references for children here (CDC 2000, ages 2–20), so this
section has no per-measurement accuracy, only: (a) does Anny's prior produce realistic height/weight
for each age, and (b) can Anny represent the 5th/50th/95th percentile child of each age and sex.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import models  # noqa: E402
from bodybench.experiment import get_density, seed_all  # noqa: E402
from bodybench.fit import fit_all, measure  # noqa: E402
from bodybench.measure import IDX, Measurer  # noqa: E402
from bodybench.paths import DATA, FIGURES, RESULTS  # noqa: E402
from bodybench.render import row_figure  # noqa: E402

AGES = list(range(2, 21))


def cdc(table: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "cdc" / table)
    df = df[pd.to_numeric(df["Sex"], errors="coerce").notna()].astype(float)
    df["sex"] = (df["Sex"] == 2).astype(int)  # CDC: 1 male, 2 female
    return df


def at_age(df: pd.DataFrame, sex: int, age: float) -> pd.Series:
    sub = df[df.sex == sex]
    return sub.iloc[(sub["Agemos"] - age * 12).abs().argmin()]


def main():
    seed_all()
    measurer = Measurer().cuda()
    model = models.load("anny")
    density = get_density(model, measurer, "anny")
    from anny.shape_distribution import SimpleShapeDistribution

    stat, wt = cdc("statage.csv"), cdc("wtage.csv")
    dist = SimpleShapeDistribution(model.model)
    mapping = dist.morphological_age_mapping
    out = {"density_kg_m3": density, "prior": [], "fits": []}

    # (a) Prior: sample 512 bodies per age and sex from Anny's own age-conditioned distribution.
    for age in AGES:
        for s in (0, 1):
            sex = torch.full((512,), s, device="cuda")
            z = model.sample(sex, morph_age=(age, age + 1e-3))
            with torch.no_grad():
                m = measure(model, measurer, z, sex).cpu().numpy()
            h, w = m[:, IDX["height"]], m[:, IDX["weight"]]
            ref_h, ref_w = at_age(stat, s, age), at_age(wt, s, age)
            out["prior"].append({
                "age": age, "sex": s,
                "anny_height_p5_p50_p95": np.percentile(h, [5, 50, 95]).round(1).tolist(),
                "cdc_height_p5_p50_p95": [round(ref_h[p], 1) for p in ("P5", "P50", "P95")],
                "anny_weight_p5_p50_p95": np.percentile(w, [5, 50, 95]).round(1).tolist(),
                "cdc_weight_p5_p50_p95": [round(ref_w[p], 1) for p in ("P5", "P50", "P95")],
            })

    # (b) Fits: P5 / P50 / P95 child (height and weight at the same percentile), age slider frozen.
    rows = [(age, s, p) for age in AGES for s in (0, 1) for p in ("P5", "P50", "P95")]
    target = np.full((len(rows), 17), np.nan, np.float32)
    sex = np.array([r[1] for r in rows])
    z0 = np.zeros((len(rows), model.dim), np.float32)
    for i, (age, s, p) in enumerate(rows):
        target[i, IDX["height"]] = at_age(stat, s, age)[p]
        target[i, IDX["weight"]] = at_age(wt, s, age)[p]
        anny_age = mapping.morphological_to_anny_age(torch.tensor([float(age)], device="cuda")).item()
        z0[i] = model.init(torch.tensor([s], device="cuda")).cpu().numpy()[0]
        z0[i, model._age] = float(model._logit(torch.tensor(min(max(anny_age, 1e-3), 1 - 1e-3))))
    mask = ~np.isnan(target)
    z, pred = fit_all(model, measurer, target, mask, sex, z0=z0, steps=300, prior_weight=0.003,
                      freeze=[model._age])
    for i, (age, s, p) in enumerate(rows):
        out["fits"].append({"age": age, "sex": s, "percentile": p,
                            "target_height_cm": float(target[i, IDX["height"]]),
                            "target_weight_kg": float(target[i, IDX["weight"]]),
                            "height_err_mm": float(abs(pred[i, IDX["height"]] - target[i, IDX["height"]]) * 10),
                            "weight_err_kg": float(abs(pred[i, IDX["weight"]] - target[i, IDX["weight"]]))})
    (RESULTS / "children.json").write_text(json.dumps(out, indent=2))
    np.savez(RESULTS / "children_fits.npz", z=z, pred=pred, target=target, sex=sex,
             rows=np.array([f"{a}|{s}|{p}" for a, s, p in rows]))

    # Figure: P50 boys and girls at a few ages.
    faces = measurer.faces.cpu().numpy()
    for s, label in ((0, "boys"), (1, "girls")):
        show = [i for i, (a, ss, p) in enumerate(rows) if ss == s and p == "P50" and a in (2, 4, 6, 9, 12, 15, 18, 20)]
        with torch.no_grad():
            verts = model.decode(torch.as_tensor(z[show], device="cuda"),
                                 torch.as_tensor(sex[show], device="cuda")).cpu().numpy()
        row_figure(list(verts), faces, [f"{rows[i][0]} y\n{target[i, 0]:.0f} cm" for i in show],
                   FIGURES / f"children_{label}.png", spacing=0.8,
                   title=f"Anny fitted to CDC 50th-percentile {label} (height + weight)")
    print("done", json.dumps(out["fits"][:3]))


if __name__ == "__main__":
    main()
