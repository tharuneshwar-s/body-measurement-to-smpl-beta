"""Masked-input MLP: any subset of measurements (+ sex) -> body-model latent. Used as a fast initial guess."""
import numpy as np
import torch

from .measure import IDX, MEASUREMENTS

N = len(MEASUREMENTS)


class MaskedMLP(torch.nn.Module):
    def __init__(self, out_dim: int, meas_mean, meas_std, z_mean, z_std, hidden: int = 256):
        super().__init__()
        self.register_buffer("meas_mean", torch.as_tensor(meas_mean, dtype=torch.float32))
        self.register_buffer("meas_std", torch.as_tensor(meas_std, dtype=torch.float32))
        self.register_buffer("z_mean", torch.as_tensor(z_mean, dtype=torch.float32))
        self.register_buffer("z_std", torch.as_tensor(z_std, dtype=torch.float32))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 * N + 2, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, out_dim),
        )

    def features(self, meas, mask, sex):
        x = torch.where(mask, (torch.nan_to_num(meas) - self.meas_mean) / self.meas_std, torch.zeros_like(meas))
        return torch.cat([x, mask.float(), torch.nn.functional.one_hot(sex, 2).float()], 1)

    def forward(self, meas, mask, sex):
        """Returns the latent z (unstandardised)."""
        return self.net(self.features(meas, mask, sex)) * self.z_std + self.z_mean


def random_masks(n: int, available: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Height and weight observed with p=0.9; every other measurement with a per-sample rate ~ U(0,1)."""
    rate = torch.rand(n, 1, generator=gen, device=available.device)
    mask = torch.rand(n, N, generator=gen, device=available.device) < rate
    hw = torch.rand(n, 2, generator=gen, device=available.device) < 0.9
    mask[:, IDX["height"]] = hw[:, 0]
    mask[:, IDX["weight"]] = hw[:, 1]
    return mask & available


def train(meas: np.ndarray, z: np.ndarray, sex: np.ndarray, epochs: int, batch: int = 512, lr: float = 2e-3,
          device: str = "cuda", seed: int = 0) -> MaskedMLP:
    meas_t = torch.as_tensor(meas, dtype=torch.float32, device=device)
    z_t = torch.as_tensor(z, dtype=torch.float32, device=device)
    sex_t = torch.as_tensor(sex, dtype=torch.long, device=device)
    available = ~torch.isnan(meas_t)
    z_std = z_t.std(0).clamp(min=1e-3)
    model = MaskedMLP(z.shape[1], np.nanmean(meas, 0), np.nanstd(meas, 0), z_t.mean(0), z_std).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(meas) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(meas), generator=gen, device=device)
        for i in range(0, len(meas), batch):
            idx = perm[i:i + batch]
            mask = random_masks(len(idx), available[idx], gen)
            pred = model.net(model.features(meas_t[idx], mask, sex_t[idx]))
            loss = ((pred - (z_t[idx] - model.z_mean) / model.z_std) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model: MaskedMLP, meas: np.ndarray, mask: np.ndarray, sex: np.ndarray, device: str = "cuda") -> np.ndarray:
    return model(torch.as_tensor(meas, dtype=torch.float32, device=device),
                 torch.as_tensor(mask, device=device),
                 torch.as_tensor(sex, dtype=torch.long, device=device)).cpu().numpy()
