"""Inputs for the web app's evaluation and initial guess (run by build_web.py).

    web_prepare.py sets      -> data/web/eval_sets.json  (ANSUR II / BodyM subjects for evaluate.mjs)
    web_prepare.py mlp       -> data/web/mlp_adult.pt    (masked MLP on synthetic adults; needs density.json)

The subject selection matches Q2 (run_q2.py) so the numbers compare directly with the research tables.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import mlp, web  # noqa: E402
from bodybench.experiment import ansur_train, arrays, eval_set, seed_all  # noqa: E402
from bodybench.paths import DATA  # noqa: E402

WEB = DATA / "web"
NPZ = WEB / "anny_web.npz"
GENDER = web.PHENOTYPES.index("gender")
_W = {}


def _rows(df):
    target, sex = arrays(df)
    return [{"sex": int(s), "dataset": d, "m": [None if np.isnan(x) else float(x) for x in t]}
            for t, s, d in zip(target, sex, df["dataset"])]


def sets():
    ev = eval_set()
    ansur_rows = np.where(ev.dataset == "ANSUR II")[0]
    keep = np.concatenate([np.random.default_rng(0).choice(ansur_rows, 512, replace=False),
                           np.where(ev.dataset == "BodyM")[0]])
    ev = ev.iloc[np.sort(keep)].reset_index(drop=True)
    out = {"density": _rows(ansur_train(512)), "tune": _rows(ansur_train(200, offset=2000)),
           "cal": _rows(ansur_train(256, offset=1280)), "eval": _rows(ev)}
    (WEB / "eval_sets.json").write_text(json.dumps(out))
    print({k: len(v) for k, v in out.items()})


def _init(density):
    _W["rt"] = web.WebAnny(NPZ)
    _W["me"] = web.WebMeasurer(_W["rt"], tuple(density))


def _measure(args):
    z, sex = args
    return _W["me"].measure(_W["rt"].coeffs(web.sigmoid(z)), int(sex))


def synthetic(n: int, seed: int = 0, morph_age=(18.0, 65.0)):
    """Adults from Anny's own shape distribution, gender set to exactly 0 or 1 (as in the app)."""
    import anny
    from anny.shape_distribution import SimpleShapeDistribution

    torch.manual_seed(seed)
    model = anny.Anny().to(dtype=torch.float64)
    sex = np.arange(n) % 2
    z = np.zeros((n, 6))
    for s in (0, 1):
        idx = np.where(sex == s)[0]
        a = torch.distributions.Uniform(torch.tensor(morph_age[0], dtype=torch.float64),
                                        torch.tensor(morph_age[1], dtype=torch.float64))
        _, ph = SimpleShapeDistribution(model, morphological_age_distribution=a).sample(len(idx))
        p = np.stack([ph[k].numpy() for k in web.PHENOTYPES], 1)
        p[:, GENDER] = float(s)
        z[idx] = web.logit(p)
    return z, sex


def train_mlp(n: int = 30000, workers: int = 11):
    density = json.loads((WEB / "density.json").read_text())["density"]
    t0 = time.time()
    z, sex = synthetic(n)
    with mp.Pool(workers, _init, (density,)) as pool:
        meas = np.stack(pool.map(_measure, list(zip(z, sex)), chunksize=64)).astype(np.float32)
    print(f"synthetic adults measured: {meas.shape} in {time.time() - t0:.0f}s", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = mlp.train(meas, z.astype(np.float32), sex, epochs=30, device=device)
    torch.save(net.state_dict(), WEB / "mlp_adult.pt")
    print("mlp saved", flush=True)


if __name__ == "__main__":
    seed_all()
    {"sets": sets, "mlp": train_mlp}[sys.argv[1]]()
