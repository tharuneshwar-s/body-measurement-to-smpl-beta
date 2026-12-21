"""Check the differentiable measurer against the reference SMPL-Anthropometry algorithm, and time each model."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import models  # noqa: E402
from bodybench.measure import CIRCUMFERENCES, IDX, JOINTS, LM, MEASUREMENTS, Measurer  # noqa: E402
from bodybench.paths import RESULTS, SMPLX_DIR  # noqa: E402


def reference_circumference(verts, faces, jreg, seg, name):
    """SMPL-Anthropometry: trimesh plane slice, body-part filter, 2D convex hull perimeter."""
    lms, (j1, j2), parts = CIRCUMFERENCES[name]
    joints = jreg @ verts
    origin = verts[[LM[l] for l in lms]].mean(0)
    normal = joints[JOINTS[j1]] - joints[JOINTS[j2]]
    segs, faces_hit = trimesh.intersections.mesh_plane(
        trimesh.Trimesh(verts, faces, process=False), plane_normal=normal, plane_origin=origin, return_faces=True)
    keep = np.isin(faces_hit, [f for p in parts for f in seg[p]])
    pts = np.unique(segs[keep].reshape(-1, 3), axis=0)
    n = normal / np.linalg.norm(normal)
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    p2 = np.stack([(pts - origin) @ u, (pts - origin) @ v], 1)
    hull = ConvexHull(p2)
    return hull.area * 100  # 2D "area" of ConvexHull is the perimeter


def main():
    dev = "cuda"
    measurer = Measurer().to(dev)
    d = np.load(SMPLX_DIR / "SMPLX_NEUTRAL.npz", allow_pickle=True)
    faces, jreg = d["f"], np.asarray(d["J_regressor"], dtype=np.float64)
    seg = json.loads((SMPLX_DIR / "smplx_body_parts_2_faces.json").read_text())

    smplx = models.load("smplx10", dev)
    torch.manual_seed(0)
    z = torch.randn(8, 10, device=dev) * 1.5
    sex = torch.tensor([0, 1] * 4, device=dev)
    with torch.no_grad():
        verts = smplx.decode(z, sex)
        ours = measurer(verts).cpu().numpy()
    errs = {}
    for name in CIRCUMFERENCES:
        ref = [reference_circumference(v.cpu().double().numpy(), faces, jreg, seg, name) for v in verts]
        errs[name] = float(np.abs(ours[:, IDX[name]] - np.array(ref)).max() * 10)  # mm
    print("max |ours - reference| per circumference (mm):", {k: round(v, 3) for k, v in errs.items()})

    # Gradient sanity: finite difference vs autograd on one measurement.
    zz = z[:1].clone().requires_grad_(True)
    m = measurer(smplx.decode(zz, sex[:1]))[0, IDX["waist"]]
    m.backward()
    eps = 1e-3
    e0 = torch.zeros_like(zz); e0[0, 0] = eps
    with torch.no_grad():
        fd = (measurer(smplx.decode(z[:1] + e0, sex[:1]))[0, IDX["waist"]] -
              measurer(smplx.decode(z[:1] - e0, sex[:1]))[0, IDX["waist"]]) / (2 * eps)
    print(f"d waist / d beta1: autograd {zz.grad[0, 0].item():.4f}, finite diff {fd.item():.4f}")

    timing = {}
    for name in models.MODEL_NAMES:
        t0 = time.time()
        model = models.load(name, dev)
        load_s = time.time() - t0
        s = torch.tensor([0, 1] * 128, device=dev)
        zz = model.init(s).requires_grad_(True)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(5):
            out = measurer(model.decode(zz, s))
            out.sum().backward()
        torch.cuda.synchronize()
        step_ms = (time.time() - t0) / 5 * 1000
        with torch.no_grad():
            mean_meas = measurer(model.decode(model.init(s[:2]), s[:2])).cpu().numpy()
        timing[name] = {"display": model.name, "dim": model.dim, "load_s": round(load_s, 1),
                        "fwd_bwd_ms_batch256": round(step_ms, 1),
                        "init_shape_male": dict(zip(MEASUREMENTS, mean_meas[0].round(1).tolist())),
                        "init_shape_female": dict(zip(MEASUREMENTS, mean_meas[1].round(1).tolist()))}
        print(name, timing[name]["display"], "dim", model.dim, "load", timing[name]["load_s"], "s, step",
              timing[name]["fwd_bwd_ms_batch256"], "ms; male init:", timing[name]["init_shape_male"])
        del model
        torch.cuda.empty_cache()
    (RESULTS / "check_measure.json").write_text(json.dumps({"circumference_max_abs_err_mm": errs,
                                                             "timing": timing}, indent=2))


if __name__ == "__main__":
    main()
