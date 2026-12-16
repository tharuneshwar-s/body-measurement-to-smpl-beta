import os
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = SERVER_DIR / "models"

# Measurement -> beta MLP (17 measurements + one-hot gender -> 10 SMPL-X betas).
MODEL_PATH = Path(os.environ.get("MODEL_PATH", MODELS_DIR / "model_2_pth.pth"))
PREPROCESSOR_PATH = Path(os.environ.get("PREPROCESSOR_PATH", MODELS_DIR / "model_2_preprocessor.json"))
OUTPUT_DIMENSION = 10

# Directory containing SMPLX_{MALE,FEMALE,NEUTRAL}.npz from https://smpl-x.is.tue.mpg.de
SMPLX_MODEL_PATH = Path(os.environ.get("SMPLX_MODEL_PATH", MODELS_DIR / "body_models" / "smplx"))

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
