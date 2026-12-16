"""Pick the prior weight on ANSUR-train subjects (never the test split): held-out error from height+weight."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import models  # noqa: E402
from bodybench.experiment import SUBSETS, abs_err_mm, ansur_train, arrays, get_density, seed_all, subset_mask  # noqa: E402
from bodybench.fit import fit_all  # noqa: E402
from bodybench.measure import IDX, Measurer  # noqa: E402
from bodybench.paths import RESULTS  # noqa: E402


def main():
    seed_all()
    measurer = Measurer().cuda()
    tune = ansur_train(256, offset=1024)  # disjoint from the density-calibration subjects
    target, sex = arrays(tune)
    out = {}
    for key in ["smplx10", "mhr", "anny", "anny_local"]:
        model = models.load(key)
        get_density(model, measurer, key)
        out[key] = {}
        for subset in ["height+weight", "+chest+hip"]:
            mask = subset_mask(target, SUBSETS[subset])
            for w in [0.003, 0.03, 0.3, 3.0]:
                _, pred = fit_all(model, measurer, target, mask, sex, steps=150, prior_weight=w)
                err = abs_err_mm(pred, target)
                held = ~mask
                held[:, IDX["weight"]] = False
                out[key][f"{subset}|{w}"] = float(np.nanmean(np.where(held, err, np.nan)))
                print(key, subset, w, round(out[key][f"{subset}|{w}"], 1), "mm", flush=True)
        del model
    (RESULTS / "tune_prior.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
