"""Differentiable anthropometry on the SMPL-X mesh topology (10,475 vertices).

Definitions follow SMPL-Anthropometry (Bojanić, MIT): lengths are distances between landmark
vertices, circumferences are the convex hull of the mesh/plane cross-section restricted to a
body part. The plane passes through landmark vertices with its normal along two SMPL-X joints.

The convex-hull perimeter is computed with Cauchy's formula, P = ∫ h(θ) dθ, where h is the
support function of the cross-section points. That is exact for the hull in the limit of many
directions, batched, and differentiable with respect to the vertices (and so the shape).
Weight = density × enclosed mesh volume.
"""
import json
import math

import numpy as np
import torch

from .paths import SMPLX_DIR

MEASUREMENTS = [
    "height", "head", "neck", "shoulder_crotch", "chest", "waist", "hip", "wrist", "bicep",
    "forearm", "arm", "inside_leg", "thigh", "calf", "ankle", "shoulder_breadth", "weight",
]
LABELS = {
    "height": "Height", "head": "Head circ.", "neck": "Neck circ.", "shoulder_crotch": "Shoulder–crotch",
    "chest": "Chest circ.", "waist": "Waist circ.", "hip": "Hip circ.", "wrist": "Wrist circ.",
    "bicep": "Bicep circ.", "forearm": "Forearm circ.", "arm": "Arm length", "inside_leg": "Inside leg",
    "thigh": "Thigh circ.", "calf": "Calf circ.", "ankle": "Ankle circ.", "shoulder_breadth": "Shoulder breadth",
    "weight": "Weight",
}
IDX = {m: i for i, m in enumerate(MEASUREMENTS)}

# SMPL-Anthropometry SMPLX_LANDMARK_INDICES
LM = {
    "HEAD_TOP": 8976, "HEAD_LEFT_TEMPLE": 1980, "NECK_ADAM_APPLE": 8940, "LEFT_HEEL": 8847,
    "RIGHT_HEEL": 8635, "LEFT_NIPPLE": 3572, "RIGHT_NIPPLE": 8340, "SHOULDER_TOP": 5616,
    "INSEAM_POINT": 5601, "BELLY_BUTTON": 5939, "BACK_BELLY_BUTTON": 5941, "PUBIC_BONE": 5949,
    "RIGHT_WRIST": 7449, "RIGHT_BICEP": 6788, "RIGHT_FOREARM": 7266, "LEFT_SHOULDER": 4442,
    "RIGHT_SHOULDER": 7218, "LOW_LEFT_HIP": 4112, "LEFT_THIGH": 3577, "LEFT_CALF": 3732, "LEFT_ANKLE": 5880,
}
JOINTS = {"pelvis": 0, "spine1": 3, "spine3": 9, "right_shoulder": 17, "right_elbow": 19, "right_wrist": 21}

LENGTHS = {
    "height": (["HEAD_TOP"], ["LEFT_HEEL", "RIGHT_HEEL"]),
    "shoulder_crotch": (["SHOULDER_TOP"], ["INSEAM_POINT"]),
    "arm": (["RIGHT_SHOULDER"], ["RIGHT_WRIST"]),
    "inside_leg": (["LOW_LEFT_HIP"], ["LEFT_ANKLE"]),
    "shoulder_breadth": (["LEFT_SHOULDER"], ["RIGHT_SHOULDER"]),
}
CIRCUMFERENCES = {
    "head": (["HEAD_LEFT_TEMPLE"], ("pelvis", "spine3"), ["head"]),
    "neck": (["NECK_ADAM_APPLE"], ("spine1", "spine3"), ["neck"]),
    "chest": (["LEFT_NIPPLE", "RIGHT_NIPPLE"], ("pelvis", "spine3"), ["spine1", "spine2"]),
    "waist": (["BELLY_BUTTON", "BACK_BELLY_BUTTON"], ("pelvis", "spine3"), ["hips", "spine"]),
    "hip": (["PUBIC_BONE"], ("pelvis", "spine3"), ["hips"]),
    "wrist": (["RIGHT_WRIST"], ("right_wrist", "right_elbow"), ["rightHand", "rightForeArm"]),
    "bicep": (["RIGHT_BICEP"], ("right_shoulder", "right_elbow"), ["rightArm"]),
    "forearm": (["RIGHT_FOREARM"], ("right_elbow", "right_wrist"), ["rightForeArm"]),
    "thigh": (["LEFT_THIGH"], ("pelvis", "spine3"), ["leftUpLeg"]),
    "calf": (["LEFT_CALF"], ("pelvis", "spine3"), ["leftLeg"]),
    "ankle": (["LEFT_ANKLE"], ("pelvis", "spine3"), ["leftLeg"]),
}


def _part_edges(faces: np.ndarray, face_ids: list[int]) -> np.ndarray:
    f = faces[face_ids]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


class Measurer(torch.nn.Module):
    def __init__(self, n_directions: int = 360):
        super().__init__()
        smplx = np.load(SMPLX_DIR / "SMPLX_NEUTRAL.npz", allow_pickle=True)
        faces = smplx["f"].astype(np.int64)
        jreg = np.asarray(smplx["J_regressor"], dtype=np.float32)
        seg = json.loads((SMPLX_DIR / "smplx_body_parts_2_faces.json").read_text())

        self.register_buffer("faces", torch.from_numpy(faces))
        joint_rows = sorted(set(JOINTS.values()))
        self._joint_pos = {name: joint_rows.index(j) for name, j in JOINTS.items()}
        self.register_buffer("jreg", torch.from_numpy(jreg[joint_rows]))
        theta = torch.arange(n_directions) * (2 * math.pi / n_directions)
        self.register_buffer("cos", theta.cos())
        self.register_buffer("sin", theta.sin())

        self.circ_names = list(CIRCUMFERENCES)
        for name, (_, _, parts) in CIRCUMFERENCES.items():
            face_ids = [i for p in parts for i in seg[p]]
            edges = _part_edges(faces, face_ids)
            self.register_buffer(f"edges_{name}", torch.from_numpy(edges))
            self.register_buffer(f"verts_{name}", torch.from_numpy(np.unique(edges)))
        self.density = {}  # (model_name, sex) -> kg/m^3, filled by calibration

    @staticmethod
    def _point(verts: torch.Tensor, names: list[str]) -> torch.Tensor:
        return verts[:, [LM[n] for n in names]].mean(1)

    def volume(self, verts: torch.Tensor) -> torch.Tensor:
        v0, v1, v2 = (verts[:, self.faces[:, k]] for k in range(3))
        return (torch.cross(v0, v1, dim=-1) * v2).sum((-1, -2)).abs() / 6.0

    def circumference(self, verts: torch.Tensor, joints: torch.Tensor, name: str) -> torch.Tensor:
        lms, (j1, j2), _ = CIRCUMFERENCES[name]
        edges = getattr(self, f"edges_{name}")
        origin = self._point(verts, lms)                                           # (B,3)
        normal = joints[:, self._joint_pos[j1]] - joints[:, self._joint_pos[j2]]
        normal = normal / normal.norm(dim=-1, keepdim=True)

        part_verts = getattr(self, f"verts_{name}")
        dist = verts.new_zeros(verts.shape[:2])
        dist[:, part_verts] = ((verts[:, part_verts] - origin[:, None]) * normal[:, None]).sum(-1)
        with torch.no_grad():
            # Half-open sides: a vertex exactly on the plane (single-landmark origins) still counts once.
            side = dist >= 0
            crossing = side[:, edges[:, 0]] != side[:, edges[:, 1]]                # (B,E)
            # Compact crossing edges to the front of each row (padded to the batch maximum).
            count = crossing.sum(1)
            m = int(count.max())
            slot = torch.cumsum(crossing, 1) - 1
            order = torch.zeros(verts.shape[0], m, dtype=torch.long, device=verts.device)
            rows = torch.arange(verts.shape[0], device=verts.device)[:, None].expand_as(crossing)
            order[rows[crossing], slot[crossing]] = torch.arange(edges.shape[0], device=verts.device).expand_as(
                crossing)[crossing]
            valid = torch.arange(m, device=verts.device)[None] < count[:, None]
            ia, ib = edges[order, 0], edges[order, 1]                              # (B,m) vertex ids
        da, db = torch.gather(dist, 1, ia), torch.gather(dist, 1, ib)
        a = torch.gather(verts, 1, ia[..., None].expand(-1, -1, 3))
        b = torch.gather(verts, 1, ib[..., None].expand(-1, -1, 3))
        t = da / torch.where(valid, da - db, torch.ones_like(da))
        p = a + t[..., None] * (b - a) - origin[:, None]                          # (B,m,3)

        helper = torch.zeros_like(normal)
        use_y = normal[:, 0].abs() > 0.9
        helper[~use_y, 0] = 1.0
        helper[use_y, 1] = 1.0
        u = torch.cross(normal, helper, dim=-1)
        u = u / u.norm(dim=-1, keepdim=True)
        v = torch.cross(normal, u, dim=-1)
        x = (p * u[:, None]).sum(-1)
        y = (p * v[:, None]).sum(-1)
        support = x[..., None] * self.cos + y[..., None] * self.sin               # (B,m,K)
        support = support.masked_fill(~valid[..., None], float("-inf"))
        h = support.max(dim=1).values                                              # (B,K)
        return h.mean(1) * 2 * math.pi

    def forward(self, verts: torch.Tensor, density: torch.Tensor | float = 1000.0) -> torch.Tensor:
        """verts: (B,10475,3) in metres, SMPL-X topology. Returns (B,17): cm, and kg for weight."""
        joints = torch.einsum("jv,bvc->bjc", self.jreg, verts)
        out = verts.new_empty(verts.shape[0], len(MEASUREMENTS))
        for name, (p1, p2) in LENGTHS.items():
            out[:, IDX[name]] = (self._point(verts, p1) - self._point(verts, p2)).norm(dim=-1) * 100
        for name in self.circ_names:
            out[:, IDX[name]] = self.circumference(verts, joints, name) * 100
        out[:, IDX["weight"]] = self.volume(verts) * density
        return out
