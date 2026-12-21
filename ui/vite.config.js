import { createReadStream, existsSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Optional SMPL-X: if the user placed their own SMPLX_*.npz files in server/models/body_models/smplx
// (or SMPLX_MODEL_PATH), serve them at /smplx/ in dev, the same way serve.py does in production.
const SMPLX_DIR = process.env.SMPLX_MODEL_PATH
  ?? fileURLToPath(new URL("../server/models/body_models/smplx", import.meta.url));
const SMPLX_FILES = { male: "SMPLX_MALE.npz", female: "SMPLX_FEMALE.npz" };

function localSmplx() {
  return {
    name: "local-smplx",
    configureServer(server) {
      server.middlewares.use("/smplx", (req, res, next) => {
        const files = existsSync(SMPLX_DIR) ? readdirSync(SMPLX_DIR) : [];
        if (req.url === "/index.json") {
          const available = Object.fromEntries(
            Object.entries(SMPLX_FILES).filter(([, f]) => files.includes(f)).map(([g, f]) => [g, `/smplx/${f}`]),
          );
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify(available));
          return;
        }
        const name = decodeURIComponent(req.url.slice(1));
        if (!Object.values(SMPLX_FILES).includes(name) || !files.includes(name)) return next();
        res.setHeader("Content-Type", "application/octet-stream");
        createReadStream(resolve(SMPLX_DIR, name)).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), localSmplx()],
  worker: { format: "es" },
});
