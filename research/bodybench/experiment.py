"""Shared experiment plumbing: datasets as arrays, density calibration cache, metrics."""
import json

import numpy as np
import pandas as pd
import torch

from . import data, models
from .fit import calibrate_density
from .measure import IDX, MEASUREMENTS, Measurer
from .paths import RESULTS

SUBSETS = {
    "height+weight": ["height", "weight"],
    "+waist": ["height", "weight", "waist"],
    "+chest+hip": ["height", "weight", "waist", "chest", "hip"],
    "all": MEASUREMENTS,
}


def arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df[MEASUREMENTS].to_numpy(np.float32), df["sex"].to_numpy(np.int64)


def subset_mask(target: np.ndarray, names: list[str]) -> np.ndarray:
    mask = np.zeros_like(target, dtype=bool)
    mask[:, [IDX[n] for n in names]] = True
    return mask & ~np.isnan(target)


def eval_set(seed: int = 0) -> pd.DataFrame:
    ansur = data.load_ansur(seed)
    bodym = data.load_bodym()
    return pd.concat([ansur[ansur.split == "test"], bodym[bodym.split.isin(["testA", "testB"])]], ignore_index=True)


def ansur_train(n: int, seed: int = 0, offset: int = 0) -> pd.DataFrame:
    df = data.load_ansur(seed)
    df = df[df.split == "train"].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.iloc[offset:offset + n].reset_index(drop=True)


def get_density(model: models.BodyModel, measurer: Measurer, model_key: str, n: int = 512, steps: int = 250
                ) -> list[float]:
    path = RESULTS / "density.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    if model_key not in cache:
        cal = ansur_train(n)
        target, sex = arrays(cal)
        cache[model_key] = calibrate_density(model, measurer, target, sex, steps=steps)
        path.write_text(json.dumps(cache, indent=2))
    measurer.density[model.name] = cache[model_key]
    return cache[model_key]


def abs_err_mm(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Absolute error, mm for lengths (cm*10), kg for weight. NaN where the target is missing."""
    return np.abs(pred - target) * UNIT_SCALE


UNIT_SCALE = np.where(np.arange(len(MEASUREMENTS)) == IDX["weight"], 1.0, 10.0).astype(np.float32)


def seed_all(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
