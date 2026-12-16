"""Q1, representation ceiling: fit each model to every available measurement of each real subject.

Also evaluates the original v1 MLP (17 measurements + gender -> SMPL-X β10) on ANSUR test, and
fits a slice of ANSUR train for each model (pseudo-labels for Q3's real-data MLP).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RESEARCH))
from bodybench import models  # noqa: E402
from bodybench.experiment import abs_err_mm, ansur_train, arrays, eval_set, get_density, seed_all  # noqa: E402
from bodybench.fit import fit_all, measure  # noqa: E402
from bodybench.measure import MEASUREMENTS, Measurer  # noqa: E402
from bodybench.paths import RESULTS  # noqa: E402

V1_KEYS = {
    "height": "height", "head": "headCircumference", "neck": "neckCircumference",
    "shoulder_crotch": "shoulderToCrotchHeight", "chest": "chestCircumference", "waist": "waistCircumference",
    "hip": "hipCircumference", "wrist": "wristCircumference", "bicep": "bicepCircumference",
    "forearm": "forearmCircumference", "arm": "armLength", "inside_leg": "insideLegHeight",
    "thigh": "thighCircumference", "calf": "calfCircumference", "ankle": "ankleCircumference",
    "shoulder_breadth": "shoulderBreadth", "weight": "weight",
}


def v1_predict(target: np.ndarray, sex: np.ndarray) -> np.ndarray:
    server = RESEARCH.parent / "server"
    sys.path.insert(0, str(server))
    from lib.utils import BetaPredictor  # the app's own predictor, preprocessor JSON + weights

    predictor = BetaPredictor()
    betas = []
    for row, s in zip(target, sex):
        meas = {V1_KEYS[m]: float(v) for m, v in zip(MEASUREMENTS, row)}
        betas.append(predictor.predict(meas, "female" if s else "male")[0].numpy())
    return np.stack(betas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=models.MODEL_NAMES)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--prior", type=float, default=0.003)
    ap.add_argument("--train-fits", type=int, default=2048, help="ANSUR-train subjects to fit for Q3")
    ap.add_argument("--train-models", nargs="+", default=["smplx10", "mhr", "anny", "anny_local"])
    args = ap.parse_args()

    seed_all()
    measurer = Measurer().cuda()
    ev = eval_set()
    target, sex = arrays(ev)
    mask = ~np.isnan(target)
    ev[["dataset", "subject", "split", "sex"]].to_csv(RESULTS / "q1_subjects.csv", index=False)
    np.save(RESULTS / "q1_target.npy", target)
    train = ansur_train(args.train_fits, offset=2048)  # disjoint from calibration (0..511) and tuning (1024..1279)
    t_target, t_sex = arrays(train)

    for key in args.models:
        model = models.load(key)
        density = get_density(model, measurer, key)
        z, pred = fit_all(model, measurer, target, mask, sex, steps=args.steps, prior_weight=args.prior)
        err = abs_err_mm(pred, target)
        np.savez(RESULTS / f"q1_{key}.npz", z=z, pred=pred, err=err)
        print(key, model.name, "density", [round(d) for d in density],
              "mean abs err (mm/kg):", dict(zip(MEASUREMENTS, np.nanmean(err, 0).round(1))), flush=True)
        if key in args.train_models and args.train_fits:
            tz, tpred = fit_all(model, measurer, t_target, ~np.isnan(t_target), t_sex, steps=args.steps,
                                prior_weight=args.prior)
            np.savez(RESULTS / f"q3_trainfits_{key}.npz", z=tz, pred=tpred, target=t_target, sex=t_sex)
        del model
        torch.cuda.empty_cache()

    # v1: the app's MLP, SMPL-X β10, ANSUR test only (needs all 17 inputs).
    model = models.load("smplx10")
    get_density(model, measurer, "smplx10")
    ansur = (ev.dataset == "ANSUR II").to_numpy()
    betas = v1_predict(target[ansur], sex[ansur])
    with torch.no_grad():
        pred = measure(model, measurer, torch.as_tensor(betas, device="cuda"),
                       torch.as_tensor(sex[ansur], device="cuda")).cpu().numpy()
    err = abs_err_mm(pred, target[ansur])
    np.savez(RESULTS / "q1_v1.npz", z=betas, pred=pred, err=err, rows=np.where(ansur)[0])
    print("v1 MLP mean abs err:", dict(zip(MEASUREMENTS, np.nanmean(err, 0).round(1))))
    (RESULTS / "q1_args.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
