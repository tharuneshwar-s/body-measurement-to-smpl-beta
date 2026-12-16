import torch

from config.config import MODEL_PATH, OUTPUT_DIMENSION


class RegressionModel(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, 64)
        self.fc2 = torch.nn.Linear(64, 128)
        self.fc3 = torch.nn.Linear(128, output_dim)
        self.relu = torch.nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def load_pth_model(input_dim: int) -> RegressionModel:
    model = RegressionModel(input_dim, OUTPUT_DIMENSION)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    return model
