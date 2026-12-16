"""Serve the built web app locally, with optional SMPL-X support. Standard library only.

    cd ui && npm run build && cd .. && python serve.py      # http://127.0.0.1:8000

The public demo (Anny) needs no server. SMPL-X model files are licensed by MPI-IS and cannot be
redistributed; if you have downloaded them yourself, put SMPLX_MALE.npz / SMPLX_FEMALE.npz in
server/models/body_models/smplx/ (or set SMPLX_MODEL_PATH) and this server exposes them to the app at
/smplx/, so the SMPL-X option loads them automatically. Files never leave your machine.
"""
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "ui" / "dist"
SMPLX_DIR = Path(os.environ.get("SMPLX_MODEL_PATH", ROOT / "server" / "models" / "body_models" / "smplx"))
SMPLX_FILES = {"male": "SMPLX_MALE.npz", "female": "SMPLX_FEMALE.npz"}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/smplx/index.json":
            available = {g: f"/smplx/{f}" for g, f in SMPLX_FILES.items() if (SMPLX_DIR / f).is_file()}
            body = json.dumps(available).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/smplx/"):
            name = self.path.removeprefix("/smplx/")
            path = SMPLX_DIR / name
            if name not in SMPLX_FILES.values() or not path.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as f:
                while chunk := f.read(1 << 20):
                    self.wfile.write(chunk)
            return
        super().do_GET()


def main():
    if not (DIST / "index.html").is_file():
        raise SystemExit("ui/dist not found: run `npm run build` in ui/ first")
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8000"))
    found = [f for f in SMPLX_FILES.values() if (SMPLX_DIR / f).is_file()]
    print(f"SMPL-X files: {', '.join(found) if found else 'none (Anny only; the file picker still works)'}")
    print(f"Serving http://{host}:{port}")
    ThreadingHTTPServer((host, port), partial(Handler, directory=str(DIST))).serve_forever()


if __name__ == "__main__":
    main()
