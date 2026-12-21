"""Rebuild everything the web app ships, in order, and verify it.

    python scripts/build_web.py

1. web_check.py            Anny native-mesh measurement definitions + Python reference checks
2. web_prepare.py sets     evaluation subjects (same selection as the research Q2)
3. evaluate.mjs density    weight density per sex, measured with the JS engine
4. web_prepare.py mlp      masked MLP (initial guess) trained on synthetic Anny adults
5. export_web.py base      bundle without calibration
6. evaluate.mjs eval       accuracy of the shipped engine on ANSUR II / BodyM; picks the fit prior
7. export_web.py final     bundle + prior, calibration, expected errors
8. engine-check.mjs        JS engine vs Python reference
"""
import os
import subprocess
import sys
import time
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
UI = RESEARCH.parent / "ui"
PY = sys.executable
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}

STEPS = [
    ([PY, "scripts/web_check.py"], RESEARCH),
    ([PY, "scripts/web_prepare.py", "sets"], RESEARCH),
    (["node", "scripts/evaluate.mjs", "density"], UI),
    ([PY, "scripts/web_prepare.py", "mlp"], RESEARCH),
    ([PY, "scripts/export_web.py", "base"], RESEARCH),
    (["node", "scripts/evaluate.mjs", "eval"], UI),
    ([PY, "scripts/export_web.py", "final"], RESEARCH),
    (["node", "scripts/engine-check.mjs"], UI),
]

if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for i, (cmd, cwd) in enumerate(STEPS, 1):
        if i < start:
            continue
        t0 = time.time()
        print(f"== step {i}: {' '.join(cmd[1:])}", flush=True)
        subprocess.run(cmd, cwd=cwd, env=ENV, check=True)
        print(f"== step {i} done in {time.time() - t0:.0f}s", flush=True)
