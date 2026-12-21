"""Shape-only wrappers for SMPL-X, Anny and MHR that output SMPL-X-topology vertices in metres.

Each model maps an unconstrained latent z (B, dim) and sex (B,) {0: male, 1: female} to rest-pose
vertices. Only identity/shape parameters are free; pose is the model's rest pose.
"""
import numpy as np
import torch

from .paths import MHR2SMPLX, MHR_ASSETS, SMPLX_DIR


class BodyModel(torch.nn.Module):
    name: str
    dim: int
    uses_sex: bool = True
    licence: str

    def decode(self, z: torch.Tensor, sex: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def prior(self, z: torch.Tensor) -> torch.Tensor:
        """Negative log prior up to a constant, per sample."""
        return 0.5 * (z ** 2).sum(-1)

    def init(self, sex: torch.Tensor) -> torch.Tensor:
        return torch.zeros(sex.shape[0], self.dim, device=sex.device)

    def sample(self, sex: torch.Tensor) -> torch.Tensor:
        return torch.randn(sex.shape[0], self.dim, device=sex.device)


class SMPLX(BodyModel):
    licence = "SMPL-X licence: non-commercial research only, no redistribution"

    def __init__(self, n_betas: int = 10):
        super().__init__()
        self.name = f"SMPL-X β{n_betas}"
        self.dim = n_betas
        templates, dirs = [], []
        for g in ("MALE", "FEMALE"):
            d = np.load(SMPLX_DIR / f"SMPLX_{g}.npz", allow_pickle=True)
            templates.append(torch.from_numpy(d["v_template"].astype(np.float32)))
            sd = d["shapedirs"][:, :, :n_betas].astype(np.float32)                 # (V,3,K)
            dirs.append(torch.from_numpy(sd.reshape(-1, n_betas).T.copy()))       # (K, V*3)
        self.register_buffer("templates", torch.stack(templates))                 # (2,V,3)
        self.register_buffer("dirs", torch.stack(dirs))                           # (2,K,V*3)

    def decode(self, z, sex):
        out = torch.empty(z.shape[0], *self.templates.shape[1:], device=z.device, dtype=z.dtype)
        for s in (0, 1):
            m = sex == s
            if m.any():
                out[m] = self.templates[s] + (z[m] @ self.dirs[s]).view(-1, *self.templates.shape[1:])
        return out


class MHR(BodyModel):
    """45 identity coefficients + 9 body-proportion scales (bounded by the rig's limits)."""

    licence = "Apache-2.0"
    uses_sex = False
    SCALE_NAMES = ["scale_spine_length", "scale_neck_length", "scale_shoulder_width", "scale_uparms",
                   "scale_lowarms", "scale_hip_width", "scale_uplegs", "scale_lowlegs", "scale_foot_length"]

    def __init__(self):
        super().__init__()
        from mhr import MHR as _MHR

        self.name = "MHR"
        self.model = _MHR.from_files(MHR_ASSETS, device="cpu", lod=1, wants_pose_correctives=False)
        for p in self.model.parameters():
            p.requires_grad_(False)
        rig = np.load(MHR_ASSETS / "rig.npz", allow_pickle=False)
        names = [str(n) for n in rig["parameter_names"]]
        idx = [names.index(n) for n in self.SCALE_NAMES]
        limits = []
        for i in idx:
            k = np.where(rig["limit_parameter_index"] == i)[0][0]
            limits.append(float(rig["limit_max"][k]))
        self.register_buffer("scale_idx", torch.tensor(idx))
        self.register_buffer("scale_limit", torch.tensor(limits))
        self.n_identity = 45
        self.dim = self.n_identity + len(idx)
        mapping = np.load(MHR2SMPLX)
        faces = self.model.faces.cpu().numpy()
        map_vertices = faces[mapping["triangle_ids"]]                                # (10475,3) MHR vertex ids
        # Only the MHR vertices under the mapped triangles are needed: blend and skin just those.
        need, local = np.unique(map_vertices, return_inverse=True)
        self.register_buffer("map_local", torch.from_numpy(local.reshape(map_vertices.shape)))
        self.register_buffer("map_bary", torch.from_numpy(mapping["baryc_coords"].astype(np.float32)))
        ct = self.model.character_torch
        need_t = torch.from_numpy(need)
        self.register_buffer("base", ct.blend_shape.base_shape[need_t].clone())
        self.register_buffer("identity_dirs", ct.blend_shape.shape_vectors[: self.n_identity, need_t].clone())
        lbs = ct.linear_blend_skinning
        remap = torch.full((lbs.num_vertices,), -1, dtype=torch.long)
        remap[need_t] = torch.arange(len(need))
        keep = remap[lbs.vert_indices_flattened] >= 0
        self.register_buffer("skin_vert", remap[lbs.vert_indices_flattened][keep])
        self.register_buffer("skin_joint", lbs.skin_indices_flattened[keep].long())
        self.register_buffer("skin_weight", lbs.skin_weights_flattened[keep])
        self.n_need = len(need)

    def decode(self, z, sex):
        from mhr._torch_rig import _state_multiply, _transform_points

        ct = self.model.character_torch
        identity = z[:, : self.n_identity]
        scales = torch.tanh(z[:, self.n_identity:]) * self.scale_limit
        params = z.new_zeros(z.shape[0], 204 + 117).index_copy(1, self.scale_idx, scales)
        skel = ct.joint_parameters_to_skeleton_state(ct.model_parameters_to_joint_parameters(params))
        joint_state = _state_multiply(skel, ct.linear_blend_skinning.inverse_bind_pose)
        rest = self.base + torch.einsum("nvd,bn->bvd", self.identity_dirs, identity)  # (B,need,3)
        moved = _transform_points(joint_state.index_select(1, self.skin_joint),
                                  rest.index_select(1, self.skin_vert)) * self.skin_weight[:, None]
        verts = torch.zeros_like(rest).index_add(1, self.skin_vert, moved) / 100.0   # cm -> m
        tri = verts[:, self.map_local]                                               # (B,10475,3,3)
        return (tri * self.map_bary[None, :, :, None]).sum(2)

    def decode_reference(self, z):
        """Full MHR forward + mapping, used to check `decode`."""
        scales = torch.tanh(z[:, self.n_identity:]) * self.scale_limit
        params = z.new_zeros(z.shape[0], 204).index_copy(1, self.scale_idx, scales)
        verts, _ = self.model(z[:, : self.n_identity], params, None, apply_correctives=False)
        faces = self.model.faces
        mapping = np.load(MHR2SMPLX)
        tri = (verts / 100.0)[:, faces[torch.from_numpy(mapping["triangle_ids"]).to(z.device)]]
        return (tri * self.map_bary[None, :, :, None]).sum(2)

    def sample(self, sex):
        z = torch.randn(sex.shape[0], self.dim, device=sex.device)
        # Scales: N(0, (limit/3)^2) clipped inside the limits, expressed in the tanh latent.
        s = (torch.randn(sex.shape[0], self.dim - self.n_identity, device=sex.device) / 3).clamp(-0.95, 0.95)
        z[:, self.n_identity:] = torch.atanh(s)
        return z


class Anny(BodyModel):
    """Phenotype sliders in [0,1] (sigmoid latent), optionally plus local changes in [-1,1] (tanh latent)."""

    licence = "Apache-2.0 code, CC0 assets (SMPL-X topology mapping: non-commercial)"

    def __init__(self, local_changes: bool = False, device: str = "cuda"):
        super().__init__()
        import anny

        self.model = anny.Anny(topology="smplx", local_changes="default" if local_changes else "none").to(
            device=device, dtype=torch.float32)
        self.phenotypes = list(self.model.phenotype_labels)
        self.n_pheno = len(self.phenotypes)
        self.n_local = len(self.model.local_change_labels)
        self.dim = self.n_pheno + self.n_local
        self.name = f"Anny-{self.dim}"
        self._gender = self.phenotypes.index("gender")
        self._age = self.phenotypes.index("age")
        self.adult_age = 0.8  # AnnyInverter's adult starting point

    def sliders(self, z):
        pheno = torch.sigmoid(z[:, : self.n_pheno])
        local = torch.tanh(z[:, self.n_pheno:])
        return pheno, local

    def decode(self, z, sex):
        pheno, local = self.sliders(z)
        coeffs = self.model._get_phenotype_blendshape_coefficients(
            pheno, local, z.new_zeros(z.shape[0], 0))
        verts = self.model.get_rest_vertices(coeffs)
        return verts

    @staticmethod
    def _logit(p):
        p = torch.as_tensor(p).clamp(1e-4, 1 - 1e-4)
        return torch.log(p / (1 - p))

    def init(self, sex):
        z = torch.zeros(sex.shape[0], self.dim, device=sex.device)
        z[:, self._gender] = self._logit(sex.float().clamp(0.02, 0.98))
        z[:, self._age] = self._logit(torch.tensor(self.adult_age))
        return z

    def prior(self, z):
        # Shrink sliders towards their initial value for this sex/age; local changes towards 0.
        return 0.5 * (z[:, self.n_pheno:] ** 2).sum(-1) * 4 + 0.05 * (z[:, : self.n_pheno] ** 2).sum(-1)

    def sample(self, sex, morph_age=(18.0, 65.0)):
        from anny.shape_distribution import SimpleShapeDistribution

        out = torch.zeros(sex.shape[0], self.dim, device=sex.device)
        for s in (0, 1):
            m = sex == s
            n = int(m.sum())
            if n == 0:
                continue
            dev = self.model.device
            g = torch.distributions.Uniform(torch.tensor(0.5 * s, device=dev), torch.tensor(0.5 + 0.5 * s, device=dev))
            a = torch.distributions.Uniform(torch.tensor(float(morph_age[0]), device=dev),
                                            torch.tensor(float(morph_age[1]), device=dev))
            dist = SimpleShapeDistribution(self.model, morphological_age_distribution=a, gender_distribution=g)
            _, ph = dist.sample(n)
            p = torch.stack([ph[k].float().cpu() for k in self.phenotypes], 1)
            p[:, self._gender] = float(s)  # pure male / female
            out[m, : self.n_pheno] = self._logit(p).to(sex.device)
        return out


def load(name: str, device: str = "cuda") -> BodyModel:
    if name == "smplx10":
        return SMPLX(10).to(device)
    if name == "smplx300":
        return SMPLX(300).to(device)
    if name == "mhr":
        return MHR().to(device)
    if name == "anny":
        return Anny(local_changes=False, device=device)
    if name == "anny_local":
        return Anny(local_changes=True, device=device)
    raise KeyError(name)


MODEL_NAMES = ["smplx10", "smplx300", "mhr", "anny", "anny_local"]
