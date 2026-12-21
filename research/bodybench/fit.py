"""Gradient-descent fitting of a body model's shape to any subset of measurements."""
import math

import numpy as np
import torch

from .measure import IDX, Measurer
from .models import BodyModel


def density_for(measurer: Measurer, model: BodyModel, sex: torch.Tensor) -> torch.Tensor:
    d = measurer.density.get(model.name)
    if d is None:
        return torch.full(sex.shape, 1000.0, device=sex.device)
    return torch.tensor(d, device=sex.device)[sex]


def measure(model: BodyModel, measurer: Measurer, z: torch.Tensor, sex: torch.Tensor) -> torch.Tensor:
    return measurer(model.decode(z, sex), density_for(measurer, model, sex))


def fit(model: BodyModel, measurer: Measurer, target: torch.Tensor, mask: torch.Tensor, sex: torch.Tensor,
        z0: torch.Tensor | None = None, steps: int = 300, lr: float = 0.05, prior_weight: float = 0.01,
        freeze: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimise the mean squared percentage error on masked measurements + prior. One batch.

    `freeze` lists latent dimensions kept at their initial value (e.g. Anny's age slider)."""
    z = (model.init(sex) if z0 is None else z0.clone()).requires_grad_(True)
    if freeze:
        keep = torch.ones(z.shape[1], device=z.device)
        keep[freeze] = 0
        z.register_hook(lambda g: g * keep)
    opt = torch.optim.Adam([z], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)) * 0.95 + 0.05)
    safe_target = torch.where(mask, target, torch.ones_like(target))
    n = mask.sum(1).clamp(min=1)
    for _ in range(steps):
        m = measure(model, measurer, z, sex)
        pct = (m - safe_target) / safe_target * 100
        data = (pct.square() * mask).sum(1) / n
        loss = (data + prior_weight * model.prior(z)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        m = measure(model, measurer, z, sex)
    return z.detach(), m


def fit_all(model, measurer, target: np.ndarray, mask: np.ndarray, sex: np.ndarray, z0: np.ndarray | None = None,
            batch: int = 256, device: str = "cuda", **kw) -> tuple[np.ndarray, np.ndarray]:
    zs, ms = [], []
    for i in range(0, len(target), batch):
        sl = slice(i, i + batch)
        t = torch.as_tensor(np.nan_to_num(target[sl]), dtype=torch.float32, device=device)
        k = torch.as_tensor(mask[sl], device=device)
        s = torch.as_tensor(sex[sl], device=device)
        init = None if z0 is None else torch.as_tensor(z0[sl], dtype=torch.float32, device=device)
        z, m = fit(model, measurer, t, k, s, init, **kw)
        zs.append(z.cpu().numpy())
        ms.append(m.cpu().numpy())
    return np.concatenate(zs), np.concatenate(ms)


def calibrate_density(model, measurer, target, sex, batch=256, device="cuda", **kw) -> list[float]:
    """Fit all non-weight measurements, then density = median(weight / volume) per sex."""
    mask = ~np.isnan(target)
    mask[:, IDX["weight"]] = False
    z, _ = fit_all(model, measurer, target, mask, sex, batch=batch, device=device, **kw)
    vols = []
    with torch.no_grad():
        for i in range(0, len(z), batch):
            zz = torch.as_tensor(z[i:i + batch], device=device)
            ss = torch.as_tensor(sex[i:i + batch], device=device)
            vols.append(measurer.volume(model.decode(zz, ss)).cpu().numpy())
    ratio = target[:, IDX["weight"]] / np.concatenate(vols)
    return [float(np.median(ratio[sex == s])) for s in (0, 1)]
