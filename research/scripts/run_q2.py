"""Q2 (partial input) and Q3 (synthetic vs real training data).

For each input subset, every method predicts the measurements that were NOT given; we report the
absolute error on those held-out measurements.

Methods
- ridge:        regression straight from the given measurements to the others, trained on ANSUR train
                (no body model; the honest baseline).
- fit:          gradient-descent fit of the body model to the given measurements, from the prior mean.
- mlp_syn:      masked MLP trained on synthetic bodies sampled from the model's own prior.
- mlp_syn+fit:  mlp_syn as the starting point, then the fit.
- mlp_real:     the same MLP trained on ANSUR-train subjects (latents from Q1 fits).    [Q3]
- mlp_real+fit: mlp_real as the starting point, then the fit.                          [Q3]

"cal" variants apply a per-measurement linear map (truth ≈ a + b·prediction) learned on 256
ANSUR-train subjects, which absorbs definition offsets between tape measures and mesh loops.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import data, mlp, models  # noqa: E402
from bodybench.experiment import (SUBSETS, abs_err_mm, ansur_train, arrays, eval_set, get_density,  # noqa: E402
                                  seed_all, subset_mask)
from bodybench.fit import fit_all, measure  # noqa: E402
from bodybench.measure import IDX, MEASUREMENTS, Measurer  # noqa: E402
from bodybench.paths import RESULTS  # noqa: E402


def synthetic(model, measurer, n: int, batch: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sex = torch.arange(n, device="cuda") % 2
    z = model.sample(sex)
    meas = []
    with torch.no_grad():
        for i in range(0, n, batch):
            meas.append(measure(model, measurer, z[i:i + batch], sex[i:i + batch]).cpu())
    return torch.cat(meas).numpy(), z.cpu().numpy(), sex.cpu().numpy()


def ridge_predict(train_df: pd.DataFrame, given: list[str], test_target: np.ndarray, test_sex: np.ndarray) -> np.ndarray:
    pred = np.full_like(test_target, np.nan)
    X = train_df[given].to_numpy()
    for s in (0, 1):
        tr = train_df.sex.to_numpy() == s
        te = test_sex == s
        for m in MEASUREMENTS:
            if m in given:
                continue
            reg = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))
            reg.fit(X[tr], train_df[m].to_numpy()[tr])
            pred[te, IDX[m]] = reg.predict(test_target[te][:, [IDX[g] for g in given]])
    return pred


def linear_calibration(cal_pred, cal_target, pred):
    out = pred.copy()
    for j in range(pred.shape[1]):
        ok = ~np.isnan(cal_pred[:, j]) & ~np.isnan(cal_target[:, j])
        if ok.sum() < 10:
            continue
        b, a = np.polyfit(cal_pred[ok, j], cal_target[ok, j], 1)
        out[:, j] = a + b * pred[:, j]
    return out


def summarise(err, held, datasets):
    """Mean held-out error per measurement and overall, per dataset."""
    out = {}
    for ds in np.unique(datasets):
        rows = datasets == ds
        e = np.where(held[rows], err[rows], np.nan)
        per = {m: (float(np.nanmean(e[:, IDX[m]])) if np.isfinite(e[:, IDX[m]]).any() else None)
               for m in MEASUREMENTS}
        lengths = [v for k, v in per.items() if v is not None and k != "weight"]
        out[ds] = {"per_measurement": per, "mean_mm": float(np.mean(lengths)) if lengths else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["smplx10", "mhr", "anny", "anny_local"])
    ap.add_argument("--subsets", nargs="+", default=["height+weight", "+waist", "+chest+hip"])
    ap.add_argument("--n-ansur-test", type=int, default=512)
    ap.add_argument("--n-synthetic", type=int, default=40000)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--warm-steps", type=int, default=100)
    ap.add_argument("--prior", type=float, default=0.03)
    args = ap.parse_args()
    seed_all()

    ev = eval_set()
    ansur_rows = np.where(ev.dataset == "ANSUR II")[0]
    keep = np.concatenate([np.random.default_rng(0).choice(ansur_rows, args.n_ansur_test, replace=False),
                           np.where(ev.dataset == "BodyM")[0]])
    ev = ev.iloc[np.sort(keep)].reset_index(drop=True)
    target, sex = arrays(ev)
    datasets = ev.dataset.to_numpy()
    cal = ansur_train(256, offset=1280)
    cal_target, cal_sex = arrays(cal)
    ansur_tr = data.load_ansur()
    ansur_tr = ansur_tr[ansur_tr.split == "train"]

    results = {"args": vars(args), "n": {ds: int((datasets == ds).sum()) for ds in np.unique(datasets)}, "runs": []}
    out_path = RESULTS / "q2.json"

    def record(model_name, subset, method, pred, cal_pred, mask, seconds):
        held = ~mask & ~np.isnan(target)
        entry = {"model": model_name, "subset": subset, "method": method, "seconds": seconds,
                 "raw": summarise(abs_err_mm(pred, target), held, datasets)}
        if cal_pred is not None:
            calibrated = linear_calibration(cal_pred, cal_target, pred)
            entry["cal"] = summarise(abs_err_mm(calibrated, target), held, datasets)
        results["runs"].append(entry)
        out_path.write_text(json.dumps(results, indent=2))
        r = entry["raw"]
        print(f"{model_name:10s} {subset:14s} {method:13s} ANSUR {r['ANSUR II']['mean_mm']:.1f} mm  "
              f"BodyM {r['BodyM']['mean_mm']:.1f} mm  ({seconds:.0f}s)", flush=True)

    for subset in args.subsets:
        given = SUBSETS[subset]
        t0 = time.time()
        pred = ridge_predict(ansur_tr, given, target, sex)
        record("none", subset, "ridge", pred, None, subset_mask(target, given), time.time() - t0)

    measurer = Measurer().cuda()
    for key in args.models:
        model = models.load(key)
        get_density(model, measurer, key)
        t0 = time.time()
        s_meas, s_z, s_sex = synthetic(model, measurer, args.n_synthetic)
        mlp_syn = mlp.train(s_meas, s_z, s_sex, epochs=30)
        real = np.load(RESULTS / f"q3_trainfits_{key}.npz")
        mlp_real = mlp.train(real["target"], real["z"], real["sex"], epochs=300)
        print(key, f"synthetic data + MLPs in {time.time() - t0:.0f}s", flush=True)

        def run(z0, steps, both=True):
            out = []
            for tgt, sx, mk in ((target, sex, mask), (cal_target, cal_sex, cal_mask)) if both else ((target, sex, mask),):
                if steps:
                    _, p = fit_all(model, measurer, tgt, mk, sx, z0=z0(tgt, mk, sx), steps=steps, prior_weight=args.prior)
                else:
                    with torch.no_grad():
                        zz = torch.as_tensor(z0(tgt, mk, sx), device="cuda")
                        p = torch.cat([measure(model, measurer, zz[i:i + 512],
                                               torch.as_tensor(sx[i:i + 512], device="cuda")) for i in
                                       range(0, len(zz), 512)]).cpu().numpy()
                out.append(p)
            return out

        for subset in args.subsets:
            given = SUBSETS[subset]
            mask, cal_mask = subset_mask(target, given), subset_mask(cal_target, given)
            prior_init = lambda t, m, s: model.init(torch.as_tensor(s, device="cuda")).cpu().numpy()  # noqa: E731
            syn_init = lambda t, m, s: mlp.predict(mlp_syn, t, m, s)  # noqa: E731
            real_init = lambda t, m, s: mlp.predict(mlp_real, t, m, s)  # noqa: E731
            for method, init, steps in (("fit", prior_init, args.steps), ("mlp_syn", syn_init, 0),
                                        ("mlp_syn+fit", syn_init, args.warm_steps), ("mlp_real", real_init, 0),
                                        ("mlp_real+fit", real_init, args.warm_steps)):
                t0 = time.time()
                pred, cal_pred = run(init, steps)
                record(model.name, subset, method, pred, cal_pred, mask, time.time() - t0)
        model = None  # free GPU memory before loading the next model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
