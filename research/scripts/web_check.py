"""Phase 1 checks for the web runtime (bodybench.web).

1. Build the export (Anny native mesh + measurement definitions).
2. Parity: numpy coefficients/vertices vs Anny's own torch code.
3. Agreement: native-mesh measurements vs the research measurer on Anny's SMPL-X-topology mesh.
4. Speed: one measure() call and one full fit.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bodybench import web  # noqa: E402
from bodybench.measure import MEASUREMENTS, Measurer  # noqa: E402
from bodybench.paths import DATA, RESULTS  # noqa: E402

OUT = DATA / "web"
OUT.mkdir(parents=True, exist_ok=True)
NPZ = OUT / "anny_web.npz"


def main():
    import anny
    from anny.shape_distribution import SimpleShapeDistribution

    t0 = time.time()
    report = web.build_export(NPZ)
    print("export", round(time.time() - t0), "s")
    print(json.dumps(report, indent=1))

    rt = web.WebAnny(NPZ)
    native = anny.Anny().to(dtype=torch.float64)
    smplx_top = anny.Anny(topology="smplx").to(dtype=torch.float64)
    torch.manual_seed(1)
    dist = SimpleShapeDistribution(native, morphological_age_distribution=torch.distributions.Uniform(
        torch.tensor(2.0, dtype=torch.float64), torch.tensor(65.0, dtype=torch.float64)))
    _, ph = dist.sample(300)
    pheno = torch.stack([ph[k].double() for k in web.PHENOTYPES], 1)
    none = pheno.new_zeros(len(pheno), 0)

    # 2) parity
    c_t = native._get_phenotype_blendshape_coefficients(pheno, none, none).numpy()
    c_np = np.stack([rt.coeffs(p) for p in pheno.numpy()])
    v_t = native.get_rest_vertices(torch.as_tensor(c_t)).numpy()
    v_np = np.stack([rt.vertices(c) for c in c_np])
    parity = {"coeff_max_abs": float(np.abs(c_t - c_np).max()),
              "vertex_max_abs_mm": float(np.abs(v_t - v_np).max() * 1000)}
    print("parity", parity)

    # 3) agreement (geometry only: density 1000 on both sides)
    ms = Measurer(n_directions=1440).double()
    vs = smplx_top.get_rest_vertices(smplx_top._get_phenotype_blendshape_coefficients(pheno, none, none))
    ref = ms(vs, 1000.0).numpy()
    me = web.WebMeasurer(rt)
    nat = np.stack([me.measure(c, 0) for c in c_np])
    diff = nat - ref
    scale = np.where(np.array(MEASUREMENTS) == "weight", 1.0, 10.0)
    agree = {m: {"mean_abs": round(float(np.abs(diff[:, i]).mean() * scale[i]), 2),
                 "bias": round(float(diff[:, i].mean() * scale[i]), 2),
                 "corr": round(float(np.corrcoef(nat[:, i], ref[:, i])[0, 1]), 5)}
             for i, m in enumerate(MEASUREMENTS)}
    print("agreement (mm, kg@1000kg/m3):")
    for m, a in agree.items():
        print(f"  {m:17s} {a}")

    # 3b) band edges vs all part edges, on shapes not used to build the band
    worst = {}
    for name in me.circ:
        full = me.full_edges[name]
        d = []
        for c in c_np:
            v, h = rt.vertices(c), rt.heads(c)
            nrm = h[me.circ[name]["normal"][0]] - h[me.circ[name]["normal"][1]]
            nrm /= np.linalg.norm(nrm)
            o = me.point(v, me.circ[name]["landmarks"])
            d.append(abs(web.circumference_of(v, o, nrm, full) - web.circumference_of(v, o, nrm, me.circ[name]["edges"])))
        worst[name] = float(np.max(d) * 1000)
    print("band vs full edges, max abs mm:", {k: round(v, 4) for k, v in worst.items()})

    # 3c) analytic weight gradient vs finite differences
    c0 = c_np[3]
    w0, gw = me.weight_and_grad(c0, 0)
    k = np.argsort(-np.abs(gw))[:5]
    fd = [(me.weight_and_grad(c0 + 1e-4 * np.eye(len(c0))[i], 0)[0] - w0) / 1e-4 for i in k]
    print("weight grad analytic vs FD:", np.round(gw[k], 3), np.round(fd, 3))

    # 4) speed
    c = c_np[0]
    t0 = time.perf_counter()
    for _ in range(50):
        me.measure(c, 0)
    t_measure = (time.perf_counter() - t0) / 50 * 1000
    target = nat[5]
    mask = np.zeros(17, bool)
    mask[[0, 16, 5, 4, 6]] = True
    z0 = web.logit(np.full(6, 0.5))
    t0 = time.perf_counter()
    z, m, calls = web.fit(me, target, mask, 0, z0)
    t_fit = time.perf_counter() - t0
    print(f"measure {t_measure:.1f} ms; fit {t_fit:.2f} s ({calls} measure calls); "
          f"residual % on given: {np.abs((m - target) / target * 100)[mask].round(3)}")
    (RESULTS / "web_check.json").write_text(json.dumps(
        {"export": report, "parity": parity, "agreement": agree, "band_max_abs_mm": worst,
         "measure_ms": t_measure, "fit_s": t_fit, "fit_calls": calls}, indent=1))


if __name__ == "__main__":
    main()
