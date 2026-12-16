from functools import lru_cache

import torch
import trimesh
from smplx import SMPLX
from trimesh.exchange.gltf import export_glb

from config.config import SMPLX_MODEL_PATH


@lru_cache(maxsize=None)
def load_smplx_model(gender: str) -> SMPLX:
    return SMPLX(model_path=str(SMPLX_MODEL_PATH), gender=gender, ext="npz")


@torch.no_grad()
def get_smplx_mesh(betas: torch.Tensor, gender: str) -> bytes:
    smplx_model = load_smplx_model(gender)
    vertices = smplx_model(betas=betas).vertices[0].numpy()
    vertices[:, 1] -= vertices[:, 1].min()  # stand on y = 0
    mesh = trimesh.Trimesh(vertices=vertices, faces=smplx_model.faces, process=False)
    return export_glb(trimesh.Scene(mesh))
