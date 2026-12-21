"""Browser-equivalent Anny runtime, measurer and fitter (numpy only).

This is the reference implementation for the web app: everything here uses only data exported
from Anny's own files (Apache-2.0 code, CC0 assets), on Anny's native mesh, and is written
so that the JavaScript port in `ui/src/engine/` can mirror it line for line.

- `build_export()` derives the measurement definitions for Anny's native mesh from the
  SMPL-Anthropometry ones (landmarks as barycentric points, plane normals from Anny bone heads,
  body parts as sets of Anny bones) and writes everything the browser needs to one .npz.
- `WebAnny` decodes the 6 phenotype sliders to vertices and bone heads.
- `WebMeasurer` measures the 17 quantities (cm, kg) with exact convex-hull perimeters.
- `fit()` is a damped Gauss-Newton (Levenberg-Marquardt) fit of the sliders to any subset of
  measurements, with a Gaussian prior around the starting point.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .measure import CIRCUMFERENCES, IDX, JOINTS, LENGTHS, LM, MEASUREMENTS

FEATURES = ["age", "gender", "muscle", "weight", "height", "proportions", "cupsize", "firmness"]
RACES = ["african", "asian", "caucasian"]
PHENOTYPES = ["gender", "age", "muscle", "weight", "height", "proportions"]
# Body bones only: candidates for plane normals and body-part membership.
_EXCLUDE = ("finger", "toe", "eye", "jaw", "tongue", "oris", "levator", "temporalis", "risorius", "special",
            "metacarpal", "breast", "orbicularis")


# --------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------

def _anny_arrays(model) -> dict:
    from anny.models.model_data import PHENOTYPE_VARIATIONS

    assert list(model.phenotype_labels) == PHENOTYPES, model.phenotype_labels
    variations = [k for f in PHENOTYPE_VARIATIONS for k in PHENOTYPE_VARIATIONS[f]]
    assert set(PHENOTYPE_VARIATIONS) == set(FEATURES) | {"race"}, list(PHENOTYPE_VARIATIONS)
    assert list(PHENOTYPE_VARIATIONS["race"]) == RACES, PHENOTYPE_VARIATIONS["race"]
    f = lambda t: t.detach().cpu().numpy()  # noqa: E731
    out = {
        "template": f(model.template_vertices).astype(np.float32),
        "blendshapes": f(model.blendshapes).astype(np.float32),
        "bone_heads": f(model.template_bone_heads).astype(np.float32),
        "bone_blendshapes": f(model.bone_heads_blendshapes).astype(np.float32),
        "faces": f(model.faces).astype(np.int32),
        "projection": f(model.phenotype_blendshape_projection).astype(np.float32),
        "variation_mask": f(model.stacked_phenotype_blend_shapes_mask).astype(np.float32),
        "vertex_bone_indices": f(model.vertex_bone_indices).astype(np.int32),
        "vertex_bone_weights": f(model.vertex_bone_weights).astype(np.float32),
        "uv": f(model.texture_coordinates).astype(np.float32),
        "face_uv": f(model.face_texture_coordinate_indices).astype(np.int32),
    }
    for feat in FEATURES:
        out[f"anchors_{feat}"] = f(model.anchors[feat]).astype(np.float32)
    meta = {"variations": variations, "variation_groups": {k: list(v) for k, v in PHENOTYPE_VARIATIONS.items()},
            "bone_labels": list(model.bone_labels), "phenotypes": PHENOTYPES,
            "extrapolate": bool(model.extrapolate_phenotypes)}
    return out, meta


def _closest_bary(verts: np.ndarray, faces: np.ndarray, points: np.ndarray):
    import trimesh
    from scipy.spatial import cKDTree

    near = cKDTree(verts).query(points, k=32)[1]
    tris, barys = [], []
    for p, vs in zip(points, near):
        cand = np.where(np.isin(faces, vs).any(1))[0]
        tri = verts[faces[cand]]
        closest = trimesh.triangles.closest_point(tri, np.repeat(p[None], len(cand), 0))
        k = int(np.argmin(np.linalg.norm(closest - p, axis=1)))
        tris.append(faces[cand[k]])
        barys.append(trimesh.triangles.points_to_barycentric(tri[k:k + 1], closest[k:k + 1])[0])
    return np.array(tris, dtype=np.int32), np.array(barys, dtype=np.float32)


def build_export(out_path: Path, n_shapes: int = 96, seed: int = 0) -> dict:
    """Write the browser bundle source (.npz + definitions .json) and return a validation report."""
    import torch
    import anny
    from anny.shape_distribution import SimpleShapeDistribution

    from .paths import SMPLX_DIR

    torch.manual_seed(seed)
    native = anny.Anny().to(dtype=torch.float64)
    smplx_top = anny.Anny(topology="smplx").to(dtype=torch.float64)
    arrays, meta = _anny_arrays(native)

    # Shapes spanning children and adults of both sexes.
    dist = SimpleShapeDistribution(native, morphological_age_distribution=torch.distributions.Uniform(
        torch.tensor(2.0, dtype=torch.float64), torch.tensor(65.0, dtype=torch.float64)))
    _, ph = dist.sample(n_shapes)
    pheno = torch.stack([ph[k].double() for k in PHENOTYPES], 1)
    pheno = torch.cat([torch.full((1, 6), 0.5, dtype=torch.float64), pheno])
    none = pheno.new_zeros(pheno.shape[0], 0)

    def rest(m):
        c = m._get_phenotype_blendshape_coefficients(pheno, none, none)
        return m.get_rest_vertices(c).numpy(), c

    vn, _ = rest(native)
    vs, _ = rest(smplx_top)
    faces_n = arrays["faces"]
    smplx = np.load(SMPLX_DIR / "SMPLX_NEUTRAL.npz", allow_pickle=True)
    jreg = np.asarray(smplx["J_regressor"], dtype=np.float64)
    seg = json.loads((SMPLX_DIR / "smplx_body_parts_2_faces.json").read_text())
    faces_s = smplx["f"].astype(np.int64)

    # 1) Landmarks: closest point on the native mean-shape mesh, as barycentric coordinates.
    lm_names = list(LM)
    tri, bary = _closest_bary(vn[0], faces_n, vs[0][[LM[n] for n in lm_names]])
    lm_err = np.stack([np.linalg.norm((vn[k][tri] * bary[..., None]).sum(1) - vs[k][[LM[n] for n in lm_names]], axis=1)
                       for k in range(len(vn))])                                     # (K, L) metres
    landmarks = {n: {"v": tri[i].tolist(), "w": bary[i].tolist()} for i, n in enumerate(lm_names)}

    # 2) Bone heads (linear in the shape coefficients, like the vertices).
    coeff_n = native._get_phenotype_blendshape_coefficients(pheno, none, none)
    heads = (native.template_bone_heads[None] + torch.einsum("bk,kjc->bjc", coeff_n, native.bone_heads_blendshapes)
             ).numpy()                                                                 # (K,104,3)
    labels = meta["bone_labels"]
    body = [i for i, b in enumerate(labels) if not any(x in b.lower() for x in _EXCLUDE)]
    joints_s = np.einsum("jv,kvc->kjc", jreg, vs)                                     # SMPL-X joints

    # 3) Body parts: native vertices labelled by their dominant bone; a bone belongs to a part when
    # most of its vertices' nearest SMPL-X vertices lie in that part.
    dominant = arrays["vertex_bone_indices"][np.arange(len(vn[0])), arrays["vertex_bone_weights"].argmax(1)]
    from scipy.spatial import cKDTree
    nearest_s = cKDTree(vs[0]).query(vn[0])[1]
    smplx_vert_part = np.full(len(vs[0]), "", dtype=object)
    for part, fids in seg.items():
        smplx_vert_part[np.unique(faces_s[fids])] = part

    # Reference circumferences on Anny's SMPL-X-topology mesh (research measurer, near-exact hull).
    from .measure import Measurer
    ref = Measurer(n_directions=1440).double()(torch.as_tensor(vs), 1000.0).numpy()   # (K,17) cm

    center = [i for i, b in enumerate(labels) if b == "root" or b.startswith(("spine", "neck", "head"))]
    right_arm = [i for i, b in enumerate(labels)
                 if b.endswith(".R") and b.split(".")[0].rstrip("0123456789") in
                 ("clavicle", "shoulder", "upperarm", "lowerarm", "wrist")]
    faces_np = faces_n.astype(np.int64)

    def edges_for(bone_ids):
        f = faces_np[np.isin(dominant, list(bone_ids))[faces_np].any(1)]
        return np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)

    def lm_point(k, names):
        return np.mean([(vn[k][landmarks[n]["v"]] * np.array(landmarks[n]["w"])[:, None]).sum(0) for n in names], 0)

    def err_for(name, lms, normal, bone_ids, shapes):
        e = edges_for(bone_ids)
        out = []
        for k in shapes:
            n = heads[k, normal[0]] - heads[k, normal[1]]
            try:
                out.append(abs(circumference_of(vn[k], lm_point(k, lms), n / np.linalg.norm(n), e) * 100
                               - ref[k, IDX[name]]))
            except Exception:  # noqa: BLE001 - degenerate section (too few points): reject this bone set
                return np.inf
        return float(np.mean(out)) * 10                                               # mm

    shapes = list(range(0, len(vn), 2))
    # Band shapes: the samples plus every corner of the 6-slider cube.
    corners = torch.tensor(np.array(np.meshgrid(*[[0.0, 1.0]] * 6)).reshape(6, -1).T, dtype=torch.float64)
    pb = torch.cat([pheno, corners])
    cb = native._get_phenotype_blendshape_coefficients(pb, pb.new_zeros(len(pb), 0), pb.new_zeros(len(pb), 0))
    vb = native.get_rest_vertices(cb).numpy()
    heads_b = (native.template_bone_heads[None] + torch.einsum("bk,kjc->bjc", cb, native.bone_heads_blendshapes)
               ).numpy()
    circ_defs, normal_err, part_err = {}, {}, {}
    for name, (lms, (j1, j2), parts) in CIRCUMFERENCES.items():
        n_s = joints_s[:, JOINTS[j1]] - joints_s[:, JOINTS[j2]]
        n_s /= np.linalg.norm(n_s, axis=-1, keepdims=True)
        cands = right_arm if name in ("wrist", "bicep", "forearm") else center
        best = None
        for a in cands:
            for b in cands:
                if a == b:
                    continue
                d = heads[:, a] - heads[:, b]
                nrm = np.linalg.norm(d, axis=-1)
                if nrm.min() < 1e-3:
                    continue
                cos = (d / nrm[:, None] * n_s).sum(-1)
                score = np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()
                if best is None or score < best[0]:
                    best = (score, a, b)
        normal = (best[1], best[2])
        # Body part: start from bones mostly inside the SMPL-X part, then greedily add/remove body
        # bones while that lowers the mean disagreement with the reference circumference.
        in_part = np.isin(smplx_vert_part[nearest_s], parts)
        frac = {int(b): in_part[dominant == b].mean() for b in np.unique(dominant)}
        bones = {b for b, f in frac.items() if f >= 0.5}
        pool = {b for b, f in frac.items() if f >= 0.02 and b in body}
        cur = err_for(name, lms, normal, bones, shapes)
        while True:
            moves = [(err_for(name, lms, normal, bones ^ {b}, shapes), b) for b in pool | bones
                     if bones ^ {b}]
            if not moves:
                break
            e, b = min(moves)
            if e > cur - 0.2:
                break
            bones ^= {b}
            cur = e
        # Band: the part edges that any sample shape (or slider-cube corner) actually cuts, plus their
        # 1-ring. Measuring only these is what keeps the browser fit fast.
        e_all = edges_for(bones)
        cut = np.zeros(len(e_all), bool)
        for k in range(len(vb)):
            n = heads_b[k, normal[0]] - heads_b[k, normal[1]]
            n /= np.linalg.norm(n)
            o = np.mean([(vb[k][landmarks[x]["v"]] * np.array(landmarks[x]["w"])[:, None]).sum(0) for x in lms], 0)
            d = (vb[k] - o) @ n
            cut |= (d[e_all[:, 0]] >= 0) != (d[e_all[:, 1]] >= 0)
        ring = np.unique(e_all[cut])
        band = e_all[np.isin(e_all, ring).any(1)]
        circ_defs[name] = {"landmarks": lms, "normal": [labels[normal[0]], labels[normal[1]]],
                           "bones": [labels[b] for b in sorted(bones)], "edges": band.tolist()}
        normal_err[name] = round(float(best[0]), 2)
        part_err[name] = round(cur, 2)

    defs = {"landmarks": landmarks, "lengths": {k: list(v) for k, v in LENGTHS.items()},
            "circumferences": circ_defs, "measurements": MEASUREMENTS, **meta}
    np.savez_compressed(out_path, **arrays)
    out_path.with_suffix(".json").write_text(json.dumps(defs, indent=1))
    return {"landmark_err_mm_max": {n: round(float(lm_err[:, i].max() * 1000), 2) for i, n in enumerate(lm_names)},
            "normal_angle_deg_mean": normal_err,
            "circumference_mean_abs_mm_vs_reference": part_err,
            "bones": {k: v["bones"] for k, v in circ_defs.items()},
            "normal_bones": {k: v["normal"] for k, v in circ_defs.items()}}


# --------------------------------------------------------------------------------------------
# Runtime (mirrored in JS)
# --------------------------------------------------------------------------------------------

def _interp(value: float, anchors: np.ndarray, extrapolate: bool) -> np.ndarray:
    n = len(anchors)
    if not extrapolate:
        value = min(max(value, anchors[0]), anchors[-1])
    idx = int(np.searchsorted(anchors, value, side="left"))
    idx = min(max(idx, 1), n - 1)
    lo, hi = anchors[idx - 1], anchors[idx]
    alpha = (value - lo) / (hi - lo)
    w = np.zeros(n, dtype=np.float64)
    w[idx - 1] = 1.0 - alpha
    w[idx] = alpha
    return w


class WebAnny:
    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.defs = json.loads(Path(npz_path).with_suffix(".json").read_text())
        self.template = d["template"].astype(np.float64)
        self.blendshapes = d["blendshapes"].astype(np.float64)           # (K,V,3)
        self.bs_flat = self.blendshapes.reshape(len(self.blendshapes), -1)
        self.bone_heads = d["bone_heads"].astype(np.float64)
        self.bone_bs = d["bone_blendshapes"].astype(np.float64)
        self.faces = d["faces"].astype(np.int64)
        self.projection = d["projection"].astype(np.float64)
        self.mask = d["variation_mask"].astype(np.float64)
        self.vertex_bone_indices = d["vertex_bone_indices"]
        self.vertex_bone_weights = d["vertex_bone_weights"]
        self.anchors = {f: d[f"anchors_{f}"].astype(np.float64) for f in FEATURES}
        self.groups = self.defs["variation_groups"]
        self.extrapolate = self.defs["extrapolate"]
        self.bone_index = {b: i for i, b in enumerate(self.defs["bone_labels"])}

    def coeffs(self, pheno: np.ndarray) -> np.ndarray:
        """pheno: (6,) sliders in [0,1] in PHENOTYPES order -> (136,) blendshape coefficients."""
        value = dict(zip(PHENOTYPES, pheno))
        phens = []
        for group in self.groups:                                                 # Anny's variation order
            if group == "race":
                phens.append(np.full(3, 1.0 / 3.0))                               # not exposed: 0.5 each -> 1/3
            else:
                phens.append(_interp(float(value.get(group, 0.5)), self.anchors[group], self.extrapolate))
        phens = np.concatenate(phens)                                             # (26,)
        w = np.prod(phens[None] * self.mask + (1.0 - self.mask), axis=1)          # (624,)
        return w @ self.projection

    def vertices(self, c: np.ndarray) -> np.ndarray:
        return self.template + (c @ self.bs_flat).reshape(-1, 3)

    def heads(self, c: np.ndarray) -> np.ndarray:
        return self.bone_heads + np.einsum("k,kjc->jc", c, self.bone_bs)


def circumference_of(v: np.ndarray, origin: np.ndarray, n: np.ndarray, edges: np.ndarray) -> float:
    """Perimeter (metres) of the convex hull of the plane (origin, unit normal n) ∩ mesh edges."""
    da = (v[edges[:, 0]] - origin) @ n
    db = (v[edges[:, 1]] - origin) @ n
    cross = (da >= 0) != (db >= 0)
    da, db, e = da[cross], db[cross], edges[cross]
    p = v[e[:, 0]] + (da / (da - db))[:, None] * (v[e[:, 1]] - v[e[:, 0]]) - origin
    helper = np.array([0.0, 1.0, 0.0]) if abs(n[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    return float(ConvexHull(np.stack([p @ u, p @ w], 1)).area)  # a 2-D hull's "area" is its perimeter


class WebMeasurer:
    """17 measurements on the native Anny mesh: cm for lengths/circumferences, kg for weight."""

    def __init__(self, anny_rt: WebAnny, density: tuple[float, float] = (1000.0, 1000.0)):
        self.rt = anny_rt
        defs = anny_rt.defs
        self.density = density
        self.lm = {n: (np.array(v["v"]), np.array(v["w"])) for n, v in defs["landmarks"].items()}
        dominant = anny_rt.vertex_bone_indices[np.arange(len(anny_rt.template)),
                                               anny_rt.vertex_bone_weights.argmax(1)]
        faces = anny_rt.faces
        self.circ = {}
        self.full_edges = {}
        for name, c in defs["circumferences"].items():
            bones = [anny_rt.bone_index[b] for b in c["bones"]]
            f = faces[np.isin(dominant, bones)[faces].any(1)]
            self.full_edges[name] = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]),
                                                      axis=1), axis=0)
            self.circ[name] = {"landmarks": c["landmarks"], "edges": np.array(c["edges"], dtype=np.int64),
                               "normal": (anny_rt.bone_index[c["normal"][0]], anny_rt.bone_index[c["normal"][1]])}
        self.lengths = defs["lengths"]
        # Vertices the non-weight measurements read: band edges + landmark triangles.
        used = [c["edges"].ravel() for c in self.circ.values()] + [v for v, _ in self.lm.values()]
        self.sub = np.unique(np.concatenate(used))
        self.bs_sub = anny_rt.blendshapes[:, self.sub].reshape(len(anny_rt.blendshapes), -1)
        self.tpl_sub = anny_rt.template[self.sub]

    def point(self, v: np.ndarray, names: list[str]) -> np.ndarray:
        return np.mean([(v[self.lm[n][0]] * self.lm[n][1][:, None]).sum(0) for n in names], axis=0)

    @staticmethod
    def volume(v: np.ndarray, faces: np.ndarray) -> float:
        v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
        return abs(float((np.cross(v0, v1) * v2).sum())) / 6.0

    def circumference(self, v, heads, name) -> float:
        c = self.circ[name]
        n = heads[c["normal"][0]] - heads[c["normal"][1]]
        return circumference_of(v, self.point(v, c["landmarks"]), n / np.linalg.norm(n), c["edges"])

    def geometry(self, v: np.ndarray, h: np.ndarray, out: np.ndarray) -> None:
        """All measurements except weight; reads only `self.sub` vertices of v."""
        for name, (p1, p2) in self.lengths.items():
            out[IDX[name]] = np.linalg.norm(self.point(v, p1) - self.point(v, p2)) * 100
        for name in self.circ:
            out[IDX[name]] = self.circumference(v, h, name) * 100

    def measure(self, c: np.ndarray, sex: int) -> np.ndarray:
        v = self.rt.vertices(c)
        out = np.empty(len(MEASUREMENTS))
        self.geometry(v, self.rt.heads(c), out)
        out[IDX["weight"]] = self.volume(v, self.rt.faces) * self.density[sex]
        return out

    def measure_partial(self, c: np.ndarray) -> np.ndarray:
        """Non-weight measurements from a partial decode (weight entry left NaN)."""
        v = np.empty_like(self.rt.template)
        v[self.sub] = self.tpl_sub + (c @ self.bs_sub).reshape(-1, 3)
        out = np.full(len(MEASUREMENTS), np.nan)
        self.geometry(v, self.rt.heads(c), out)
        return out

    def weight_and_grad(self, c: np.ndarray, sex: int) -> tuple[float, np.ndarray]:
        """Weight (kg) and its gradient w.r.t. the blendshape coefficients (analytic)."""
        v = self.rt.vertices(c)
        f = self.rt.faces
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        signed = float((np.cross(v0, v1) * v2).sum()) / 6.0
        g = np.zeros_like(v)
        np.add.at(g, f[:, 0], np.cross(v1, v2))
        np.add.at(g, f[:, 1], np.cross(v2, v0))
        np.add.at(g, f[:, 2], np.cross(v0, v1))
        s = np.sign(signed) * self.density[sex] / 6.0
        return abs(signed) * self.density[sex], self.rt.bs_flat @ (g.ravel() * s)


# --------------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------------

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(measurer: WebMeasurer, target: np.ndarray, mask: np.ndarray, sex: int, z0: np.ndarray,
        prior: float = 0.05, freeze: tuple[int, ...] = (), iters: int = 30, eps: float = 1e-3,
        tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray, int]:
    """Levenberg-Marquardt on z (logit sliders).

    Cost = mean over given measurements of (percentage error)^2 + prior * |z - z0|^2.
    Returns (z, measurements, number of measure() calls)."""
    rt = measurer.rt
    idx = np.where(mask)[0]
    w_pos = IDX["weight"]
    geo = idx[idx != w_pos]
    has_w = bool(mask[w_pos])
    free = np.array([i for i in range(len(z0)) if i not in freeze])
    t = target[idx]
    sw = 1.0 / np.sqrt(max(len(idx), 1))
    sp = np.sqrt(prior)

    def residual(z):
        m = measurer.measure(rt.coeffs(sigmoid(z)), sex)
        r = np.concatenate([(m[idx] - t) / t * 100 * sw, sp * (z[free] - z0[free])])
        return r, m

    z = z0.copy()
    r, m = residual(z)
    cost = r @ r
    lam = 1e-2
    calls = 1
    rows = {k: i for i, k in enumerate(idx)}
    for _ in range(iters):
        # Jacobian: finite differences of the cheap partial measurements; analytic weight gradient.
        J = np.zeros((len(r), len(free)))
        c = rt.coeffs(sigmoid(z))
        dc = np.empty((len(free), len(c)))
        for j, k in enumerate(free):
            zp = z.copy()
            zp[k] += eps
            cp = rt.coeffs(sigmoid(zp))
            dc[j] = (cp - c) / eps
            if len(geo):
                mp = measurer.measure_partial(cp)
                J[[rows[g] for g in geo], j] = (mp[geo] - m[geo]) / t[[rows[g] for g in geo]] * 100 * sw / eps
            J[len(idx) + j, j] = sp
        if has_w:
            _, gw = measurer.weight_and_grad(c, sex)
            J[rows[w_pos]] = dc @ gw / target[w_pos] * 100 * sw
        calls += len(free) * 0.15 + (2 if has_w else 0)  # partial decodes ≈ 15% of a full one
        g = J.T @ r
        H = J.T @ J
        improved = False
        for _ in range(6):
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            zn = z.copy()
            zn[free] += step
            rn, mn = residual(zn)
            calls += 1
            if rn @ rn < cost:
                rel = (cost - rn @ rn) / max(cost, 1e-12)
                z, r, m, cost = zn, rn, mn, rn @ rn
                lam = max(lam / 3, 1e-6)
                improved = True
                break
            lam *= 4
        if not improved or rel < tol:
            break
    return z, m, calls
