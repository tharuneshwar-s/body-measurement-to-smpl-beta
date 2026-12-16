import json
from dataclasses import dataclass

import torch

from config.config import PREPROCESSOR_PATH
from model import RegressionModel, load_pth_model


@dataclass(frozen=True)
class Feature:
    key: str
    column: str
    mean: float
    std: float


class BetaPredictor:
    """Standardises measurements, one-hot encodes gender and runs the MLP.

    The scaler statistics come from the original scikit-learn 1.2.2 ColumnTransformer
    (StandardScaler on the 17 measurements, then OneHotEncoder on gender), exported to JSON
    so they load on any scikit-learn version.
    """

    def __init__(self) -> None:
        spec = json.loads(PREPROCESSOR_PATH.read_text())
        self.features = [Feature(**f) for f in spec["features"]]
        self.genders: list[str] = spec["genders"]
        self._mean = torch.tensor([f.mean for f in self.features])
        self._std = torch.tensor([f.std for f in self.features])
        self._model: RegressionModel = load_pth_model(len(self.features) + len(self.genders))

    def encode(self, measurements: dict[str, float], gender: str) -> torch.Tensor:
        x = torch.tensor([measurements[f.key] for f in self.features], dtype=torch.float32)
        one_hot = torch.tensor([float(gender == g) for g in self.genders])
        return torch.cat([(x - self._mean) / self._std, one_hot]).unsqueeze(0)

    @torch.no_grad()
    def predict(self, measurements: dict[str, float], gender: str) -> torch.Tensor:
        return self._model(self.encode(measurements, gender))
