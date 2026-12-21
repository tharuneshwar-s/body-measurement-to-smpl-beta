"""Real anthropometry mapped onto the 17 measurement definitions (cm, kg).

ANSUR II (US Army 2012, public): mm -> cm; `weightkg` is in hectograms (per the OPEN Design Lab notes).
BodyM (Amazon, CC BY-NC 4.0): cm, measured on 3D scans; no head/neck circumference.
"""
import numpy as np
import pandas as pd

from .measure import MEASUREMENTS
from .paths import DATA

# ANSUR column(s) per measurement. Tuples are sums, ("-", a, b) is a - b.
ANSUR_MAP = {
    "height": "stature",
    "head": "headcircumference",
    "neck": "neckcircumference",
    "shoulder_crotch": ("-", "acromialheight", "crotchheight"),
    "chest": "chestcircumference",
    "waist": "waistcircumference",
    "hip": "buttockcircumference",
    "wrist": "wristcircumference",
    "bicep": "bicepscircumferenceflexed",
    "forearm": "forearmcircumferenceflexed",
    "arm": ("+", "acromionradialelength", "radialestylionlength"),
    "inside_leg": ("-", "crotchheight", "lateralmalleolusheight"),
    "thigh": "thighcircumference",
    "calf": "calfcircumference",
    "ankle": "anklecircumference",
    "shoulder_breadth": "biacromialbreadth",
}
ANSUR_NOTES = {
    "shoulder_crotch": "acromial height − crotch height (vertical), mesh: 3D shoulder-top → inseam",
    "hip": "buttock circumference (max protrusion), mesh: plane through the pubic bone",
    "bicep": "flexed biceps, mesh: relaxed arm",
    "forearm": "flexed forearm, mesh: relaxed arm",
    "arm": "acromion–radiale + radiale–stylion (along the arm)",
    "inside_leg": "crotch height − lateral malleolus height",
}

BODYM_MAP = {
    "height": "height", "shoulder_crotch": "shoulder-to-crotch", "chest": "chest", "waist": "waist",
    "hip": "hip", "wrist": "wrist", "bicep": "bicep", "forearm": "forearm", "arm": "arm-length",
    "inside_leg": "leg-length", "thigh": "thigh", "calf": "calf", "ankle": "ankle",
    "shoulder_breadth": "shoulder-breadth",
}


def _col(df: pd.DataFrame, spec) -> pd.Series:
    if isinstance(spec, str):
        return df[spec]
    op, a, b = spec
    return df[a] + df[b] if op == "+" else df[a] - df[b]


def load_ansur(seed: int = 0, test_fraction: float = 0.2) -> pd.DataFrame:
    frames = []
    for sex, fname in ((0, "ANSUR_II_MALE_Public.csv"), (1, "ANSUR_II_FEMALE_Public.csv")):
        raw = pd.read_csv(DATA / "ansur2" / fname, encoding="latin-1")
        raw.columns = [c.lower() for c in raw.columns]
        df = pd.DataFrame({m: _col(raw, s) / 10.0 for m, s in ANSUR_MAP.items()})
        df["weight"] = raw["weightkg"] / 10.0
        df["sex"] = sex
        df["age"] = raw["age"]
        df["subject"] = raw["subjectid"].astype(str)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(seed)
    df["split"] = np.where(rng.random(len(df)) < test_fraction, "test", "train")
    df["dataset"] = "ANSUR II"
    return df[["dataset", "subject", "split", "sex", "age", *MEASUREMENTS]]


def load_bodym() -> pd.DataFrame:
    frames = []
    for split in ("train", "testA", "testB"):
        meas = pd.read_csv(DATA / "bodym" / split / "measurements.csv")
        hwg = pd.read_csv(DATA / "bodym" / split / "hwg_metadata.csv")
        df = meas.merge(hwg, on="subject_id")
        out = pd.DataFrame({m: df[c] for m, c in BODYM_MAP.items()})
        out["head"] = np.nan
        out["neck"] = np.nan
        out["weight"] = df["weight_kg"]
        out["sex"] = (df["gender"].str.lower() == "female").astype(int)
        out["age"] = np.nan
        out["subject"] = df["subject_id"]
        out["split"] = split
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = "BodyM"
    return df[["dataset", "subject", "split", "sex", "age", *MEASUREMENTS]]
