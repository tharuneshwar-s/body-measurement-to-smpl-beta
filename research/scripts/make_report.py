"""Turn results/*.json|npz into figures/*.png and results/tables.md."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import models  # noqa: E402
from bodybench.experiment import get_density  # noqa: E402
from bodybench.measure import IDX, LABELS, MEASUREMENTS, Measurer  # noqa: E402
from bodybench.paths import FIGURES, RESULTS  # noqa: E402
from bodybench.render import row_figure  # noqa: E402

DISPLAY = {"smplx10": "SMPL-X β10", "smplx300": "SMPL-X β300", "mhr": "MHR", "anny": "Anny-6",
           "anny_local": "Anny-260", "v1": "v1 MLP (app today)"}
COLORS = {"SMPL-X β10": "#4C72B0", "SMPL-X β300": "#8DA0CB", "MHR": "#DD8452", "Anny-6": "#55A868",
          "Anny-260": "#2E7D32", "v1 MLP (app today)": "#999999", "ridge (no body model)": "#C44E52"}
LENGTHS = [m for m in MEASUREMENTS if m != "weight"]
lines: list[str] = []


def table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                 ("–" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def q1():
    subjects = pd.read_csv(RESULTS / "q1_subjects.csv")
    target = np.load(RESULTS / "q1_target.npy")
    per = {}
    summary = []
    for key in ["smplx10", "smplx300", "mhr", "anny", "anny_local", "v1"]:
        path = RESULTS / f"q1_{key}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        err = d["err"]
        ds = subjects.dataset.to_numpy()[d["rows"]] if "rows" in d else subjects.dataset.to_numpy()
        for name in ("ANSUR II", "BodyM"):
            rows = ds == name
            if not rows.any():
                continue
            e = err[rows]
            per[(DISPLAY[key], name)] = np.nanmean(e, 0)
            within = np.nanmax(np.where(np.isnan(e[:, :IDX["weight"]]), 0, e[:, :IDX["weight"]]), 1) <= 10
            summary.append({"model": DISPLAY[key], "dataset": name, "n": int(rows.sum()),
                            "mean length/circ. error (mm)": float(np.nanmean(e[:, [IDX[m] for m in LENGTHS]])),
                            "worst measurement": LABELS[LENGTHS[int(np.nanargmax(np.nanmean(e[:, [IDX[m] for m in LENGTHS]], 0)))]],
                            "weight error (kg)": float(np.nanmean(e[:, IDX["weight"]])),
                            "% subjects all lengths ≤ 1 cm": float(within.mean() * 100)})
    s = pd.DataFrame(summary).set_index("model")
    lines.append("## Q1 — representation ceiling\n")
    for name in ("ANSUR II", "BodyM"):
        lines.append(f"### {name}\n")
        lines.append(table(s[s.dataset == name].drop(columns="dataset")))
        lines.append("")
        cols = {m: [] for m in MEASUREMENTS}
        idx = []
        for (model, dsn), v in per.items():
            if dsn != name:
                continue
            idx.append(model)
            for m in MEASUREMENTS:
                cols[m].append(v[IDX[m]])
        df = pd.DataFrame({LABELS[m] + (" (kg)" if m == "weight" else ""): cols[m] for m in MEASUREMENTS}, index=idx)
        df.index.name = "mm"
        lines.append(table(df.T))
        lines.append("")

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), dpi=130)
    for ax, name in zip(axes, ("ANSUR II", "BodyM")):
        models_here = [m for (m, dsn) in per if dsn == name]
        w = 0.8 / len(models_here)
        x = np.arange(len(LENGTHS))
        for i, m in enumerate(models_here):
            vals = [per[(m, name)][IDX[k]] for k in LENGTHS]
            ax.bar(x + (i - (len(models_here) - 1) / 2) * w, vals, w, label=m, color=COLORS[m])
        ax.set_xticks(x, [LABELS[k] for k in LENGTHS], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("mean abs. error (mm)")
        ax.set_title(f"{name}: best-case fit to all measurements", fontsize=10)
        ax.set_yscale("symlog", linthresh=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(ncol=6, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_per_measurement.png")
    plt.close(fig)
    return target, subjects


def q1_examples(target, subjects):
    """Render one median-difficulty ANSUR subject (male, female) as fitted by every model."""
    measurer = Measurer().cuda()
    keys = [k for k in ["smplx10", "smplx300", "mhr", "anny", "anny_local"] if (RESULTS / f"q1_{k}.npz").exists()]
    ref = np.load(RESULTS / f"q1_{keys[0]}.npz")["err"]
    ansur = (subjects.dataset == "ANSUR II").to_numpy()
    picks = []
    for s in (0, 1):
        rows = np.where(ansur & (subjects.sex.to_numpy() == s))[0]
        score = np.nanmean(ref[rows], 1)
        picks.append(rows[np.argsort(score)[len(rows) // 2]])
    meshes, labels, colors = [], [], []
    for key in keys:
        model = models.load(key)
        get_density(model, measurer, key)
        z = np.load(RESULTS / f"q1_{key}.npz")["z"][picks]
        with torch.no_grad():
            v = model.decode(torch.as_tensor(z, device="cuda"),
                             torch.as_tensor(subjects.sex.to_numpy()[picks], device="cuda")).cpu().numpy()
        for j, p in enumerate(picks):
            meshes.append(v[j])
            labels.append(f"{DISPLAY[key]}\n{'M' if j == 0 else 'F'}")
            colors.append(matplotlib.colors.to_rgb(COLORS[DISPLAY[key]]))
        del model
        torch.cuda.empty_cache()
    order = [i for j in range(2) for i in range(j, len(meshes), 2)]
    row_figure([meshes[i] for i in order], measurer.faces.cpu().numpy(), [labels[i] for i in order],
               FIGURES / "q1_examples.png", spacing=1.75,
               title="Same two ANSUR subjects (median difficulty) fitted by each model",
               colors=[tuple(0.55 + 0.45 * np.array(colors[i])) for i in order])


def q2():
    path = RESULTS / "q2.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    runs = pd.DataFrame([{**{k: r[k] for k in ("model", "subset", "method", "seconds")},
                          "ANSUR raw": r["raw"]["ANSUR II"]["mean_mm"], "BodyM raw": r["raw"]["BodyM"]["mean_mm"],
                          "ANSUR cal": r.get("cal", {}).get("ANSUR II", {}).get("mean_mm", np.nan)}
                         for r in res["runs"]])
    subsets = list(dict.fromkeys(runs.subset))
    lines.append("## Q2 — partial input (error on the measurements NOT given, mm)\n")
    lines.append(f"Test subjects: {res['n']}\n")
    for col in ("ANSUR raw", "ANSUR cal", "BodyM raw"):
        piv = runs.pivot_table(index=["model", "method"], columns="subset", values=col, sort=False)[subsets]
        piv.index = [f"{m} · {k}" for m, k in piv.index]
        piv.index.name = col
        lines.append(table(piv))
        lines.append("")
    lines.append("## Q3 — synthetic vs real training data (MLP only, no fitting; mm)\n")
    q3 = runs[runs.method.isin(["mlp_syn", "mlp_real", "mlp_syn+fit", "mlp_real+fit"])]
    for col in ("ANSUR raw", "BodyM raw"):
        piv = q3.pivot_table(index=["model", "method"], columns="subset", values=col, sort=False)[subsets]
        piv.index = [f"{m} · {k}" for m, k in piv.index]
        piv.index.name = col
        lines.append(table(piv))
        lines.append("")
    lines.append("Seconds per run (whole test set):\n")
    sec = runs.pivot_table(index=["model", "method"], columns="subset", values="seconds", sort=False)[subsets]
    sec.index = [f"{m} · {k}" for m, k in sec.index]
    sec.index.name = "s"
    lines.append(table(sec, "{:.0f}"))
    lines.append("")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=130, sharey=True)
    titles = {"ANSUR cal": "ANSUR II (tape measures; body models linearly calibrated)",
              "BodyM raw": "BodyM (scan measurements; no calibration)"}
    for ax, col in zip(axes, ("ANSUR cal", "BodyM raw")):
        ridge = runs[runs.method == "ridge"].set_index("subset")[col.replace("cal", "raw")].reindex(subsets)
        ax.plot(subsets, ridge, "k--", lw=2, label="ridge on ANSUR train (no body model)")
        for model in [m for m in dict.fromkeys(runs.model) if m != "none"]:
            r = runs[(runs.model == model)]
            for method, style in (("mlp_syn+fit", "o-"), ("mlp_real", "s:")):
                vals = r[r.method == method].set_index("subset")[col].reindex(subsets)
                ax.plot(subsets, vals, style, color=COLORS.get(model),
                        label=f"{model} · {'synthetic MLP + fit' if method == 'mlp_syn+fit' else 'MLP trained on ANSUR'}")
        ax.set_title(titles[col] + ": held-out measurements", fontsize=10)
        ax.set_ylabel("mean abs. error (mm)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_partial_input.png")
    plt.close(fig)


def children():
    path = RESULTS / "children.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    prior = pd.DataFrame(res["prior"])
    fits = pd.DataFrame(res["fits"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=130, sharex=True)
    for col, s, name in ((0, 0, "boys"), (1, 1, "girls")):
        p = prior[prior.sex == s]
        for row, q, unit in ((0, "height", "cm"), (1, "weight", "kg")):
            ax = axes[row, col]
            cdc = np.array(p[f"cdc_{q}_p5_p50_p95"].tolist())
            an = np.array(p[f"anny_{q}_p5_p50_p95"].tolist())
            ax.fill_between(p.age, cdc[:, 0], cdc[:, 2], color="0.8", label="CDC P5–P95")
            ax.plot(p.age, cdc[:, 1], "k-", label="CDC median")
            ax.fill_between(p.age, an[:, 0], an[:, 2], color="#55A868", alpha=0.35, label="Anny prior P5–P95")
            ax.plot(p.age, an[:, 1], color="#2E7D32", label="Anny prior median")
            ax.set_ylabel(f"{q} ({unit})")
            ax.set_title(f"{name}: {q}", fontsize=10)
            ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel("age (years)")
    axes[1, 1].set_xlabel("age (years)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "children_growth.png")
    plt.close(fig)

    lines.append("## Children (Anny) — fitting CDC percentile children, age slider fixed\n")
    lines.append(f"Height error (mm): median {fits.height_err_mm.median():.2f}, max {fits.height_err_mm.max():.2f}. "
                 f"Weight error (kg): median {fits.weight_err_kg.median():.3f}, max {fits.weight_err_kg.max():.3f}.\n")
    worst = fits.sort_values("weight_err_kg", ascending=False).head(5)
    lines.append(table(worst.set_index("age")[["sex", "percentile", "target_height_cm", "target_weight_kg",
                                                "height_err_mm", "weight_err_kg"]], "{:.2f}"))
    lines.append("")
    p = prior.copy()
    p["Anny median height − CDC (cm)"] = [a[1] - c[1] for a, c in zip(p.anny_height_p5_p50_p95, p.cdc_height_p5_p50_p95)]
    p["Anny median weight − CDC (kg)"] = [a[1] - c[1] for a, c in zip(p.anny_weight_p5_p50_p95, p.cdc_weight_p5_p50_p95)]
    t = p.pivot_table(index="age", columns="sex", values=["Anny median height − CDC (cm)", "Anny median weight − CDC (kg)"])
    t.columns = [f"{a} {'boys' if b == 0 else 'girls'}" for a, b in t.columns]
    lines.append(table(t))
    lines.append("")


def q4():
    path = RESULTS / "q4_browser.json"
    if not path.exists():
        return
    df = pd.DataFrame(json.loads(path.read_text())).set_index("model")
    lines.append("## Q4 — browser feasibility\n")
    lines.append(table(df[["vertices", "shape_params", "download_fp16_MB", "decode_cpu_ms", "mlp_onnx_MB",
                           "redistributable", "licence", "shape_op"]], "{:.2f}"))
    lines.append("")


def main():
    check = json.loads((RESULTS / "check_measure.json").read_text())
    density = json.loads((RESULTS / "density.json").read_text())
    lines.append("# Results tables (generated by scripts/make_report.py)\n")
    lines.append("Measurer vs reference SMPL-Anthropometry, max abs. difference (mm): " +
                 ", ".join(f"{k} {v:.3f}" for k, v in check["circumference_max_abs_err_mm"].items()) + "\n")
    lines.append("Calibrated density (kg/m³, male / female): " +
                 ", ".join(f"{DISPLAY.get(k, k)} {v[0]:.0f} / {v[1]:.0f}" for k, v in density.items()) + "\n")
    target, subjects = q1()
    q2()
    children()
    q4()
    (RESULTS / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    if "--no-render" not in sys.argv:
        q1_examples(target, subjects)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
