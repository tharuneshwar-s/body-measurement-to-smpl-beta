"""Q4, browser feasibility: what a static site would have to download and compute per model."""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import mlp, models  # noqa: E402
from bodybench.paths import RESULTS, SMPLX_DIR  # noqa: E402

MB = 1024 * 1024


def onnx_size(out_dim: int) -> float:
    net = mlp.MaskedMLP(out_dim, np.zeros(17), np.ones(17), np.zeros(out_dim), np.ones(out_dim)).eval()
    buf = io.BytesIO()
    args = (torch.zeros(1, 17), torch.ones(1, 17, dtype=torch.bool), torch.zeros(1, dtype=torch.long))
    torch.onnx.export(net, args, buf, input_names=["meas", "mask", "sex"], output_names=["z"], dynamo=False)
    return len(buf.getvalue()) / MB


def cpu_ms(fn, n=20):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


def main():
    rows = []
    d = np.load(SMPLX_DIR / "SMPLX_NEUTRAL.npz", allow_pickle=True)
    v, f = d["v_template"].shape[0], d["f"].shape[0]
    for k in (10, 300):
        sd = torch.from_numpy(d["shapedirs"][:, :, :k].reshape(-1, k).T.copy().astype(np.float32))
        z = torch.zeros(1, k)
        rows.append({"model": f"SMPL-X β{k}", "vertices": v, "faces": f, "shape_params": k,
                     "download_fp16_MB": round((v * 3 * (k + 1) * 2 + f * 3 * 4) / MB, 1),
                     "shape_op": "template + Σ β·blendshape (one matrix multiply, GPU-shader friendly)",
                     "decode_cpu_ms": round(cpu_ms(lambda: z @ sd), 2),
                     "redistributable": False, "licence": models.SMPLX.licence,
                     "mlp_onnx_MB": round(onnx_size(k), 3)})

    import anny
    for local in (False, True):
        m = anny.Anny(local_changes="default" if local else "none").to(dtype=torch.float32)
        nb = m.blendshapes.shape[0]
        nv, nf = m.template_vertices.shape[0], m.faces.shape[0]
        npheno, nlocal = len(m.phenotype_labels), len(m.local_change_labels)
        ph = torch.full((1, npheno), 0.5)
        lc = torch.zeros(1, nlocal)
        fa = torch.zeros(1, 0)
        decode = lambda: m.get_rest_vertices(m._get_phenotype_blendshape_coefficients(ph, lc, fa))  # noqa: E731
        rows.append({"model": f"Anny-{npheno + nlocal} (native mesh)", "vertices": nv, "faces": nf,
                     "shape_params": npheno + nlocal, "blendshapes": nb,
                     "download_fp16_MB": round((nv * 3 * (nb + 1) * 2 + nf * 3 * 4) / MB, 1),
                     "shape_op": "slider → blendshape weights (small interpolation), then template + Σ w·blendshape",
                     "decode_cpu_ms": round(cpu_ms(decode), 2),
                     "redistributable": True, "licence": "Apache-2.0 code, CC0 assets",
                     "mlp_onnx_MB": round(onnx_size(npheno + nlocal), 3)})

    mhr = models.load("mhr", "cpu")
    nv = mhr.model.character_torch.blend_shape.base_shape.shape[0]
    nf = mhr.model.faces.shape[0]
    z = torch.zeros(1, mhr.dim)
    sex = torch.zeros(1, dtype=torch.long)
    rows.append({"model": "MHR (LOD 1)", "vertices": nv, "faces": nf, "shape_params": mhr.dim,
                 "download_fp16_MB": round((nv * 3 * 46 * 2 + nf * 3 * 4) / MB, 1),
                 "shape_op": "identity blendshapes + skeleton scaling → linear blend skinning (needs the rig in JS)",
                 "decode_cpu_ms": round(cpu_ms(lambda: mhr.decode(z, sex)), 2),
                 "redistributable": True, "licence": "Apache-2.0",
                 "mlp_onnx_MB": round(onnx_size(mhr.dim), 3)})
    (RESULTS / "q4_browser.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
