import os
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
DATA = RESEARCH / "data"
RESULTS = RESEARCH / "results"
FIGURES = RESEARCH / "figures"
SMPLX_DIR = Path(os.environ.get("SMPLX_MODEL_PATH", RESEARCH.parent / "server" / "models" / "body_models" / "smplx"))
MHR_ASSETS = DATA / "mhr" / "assets"
MHR2SMPLX = RESEARCH / "third_party" / "mhr_smplx" / "mhr2smplx_mapping.npz"

os.environ.setdefault("ANNY_CACHE_DIR", str(DATA / "anny_cache"))
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
