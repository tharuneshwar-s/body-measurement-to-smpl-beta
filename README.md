# body-measurement-to-smpl-beta

Predicts the 10 SMPL-X shape parameters (betas) from 17 body measurements plus gender, and renders the resulting body mesh in the browser.

- **Server** (`server/`): Flask. A 3-layer MLP maps standardised measurements + one-hot gender to betas; SMPL-X turns the betas into a mesh returned as GLB.
- **UI** (`ui/`): React + Vite + three.js. One slider per measurement, gender selector, live mesh and beta readout.

## Quick start

### 1. SMPL-X model files

SMPL-X can't be redistributed. Register at <https://smpl-x.is.tue.mpg.de>, download the SMPL-X model (v1.0 or v1.1, NPZ), and place the `.npz` files here:

```
server/models/body_models/smplx/
  SMPLX_FEMALE.npz
  SMPLX_MALE.npz
  SMPLX_NEUTRAL.npz
```

Or point `SMPLX_MODEL_PATH` at a directory that contains them.

### 2. Model weights

The server expects these files in `server/models/`:

| File | Content |
| --- | --- |
| `model_2_pth.pth` | MLP weights (19 inputs → 10 betas) |
| `model_2_preprocessor.json` | Per-measurement mean/std and gender categories |

Override the paths with `MODEL_PATH` / `PREPROCESSOR_PATH` if needed.

### 3. Server

Python 3.10–3.12:

```bash
cd server
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r ../requirements.txt
python app.py                 # http://127.0.0.1:5000
```

Environment variables: `HOST`, `PORT`, `CORS_ORIGINS` (comma-separated, default the Vite dev server), `SMPLX_MODEL_PATH`, `MODEL_PATH`, `PREPROCESSOR_PATH`.

### 4. UI

```bash
cd ui
npm install
cp .env.example .env          # optional; set VITE_API_URL if the server is elsewhere
npm run dev                   # http://localhost:5173
```

## API

`GET /api/meta` returns the measurement keys with their training mean/std, and the supported genders.

`POST /api/convert-measurements`

```json
{
  "gender": "female",
  "height": 165, "headCircumference": 56, "neckCircumference": 33,
  "shoulderToCrotchHeight": 61, "chestCircumference": 92, "waistCircumference": 72,
  "hipCircumference": 98, "wristCircumference": 15.5, "bicepCircumference": 27,
  "forearmCircumference": 23.5, "armLength": 51, "insideLegHeight": 76,
  "thighCircumference": 53, "calfCircumference": 35, "ankleCircumference": 22,
  "shoulderBreadth": 30, "weight": 60
}
```

Lengths are in cm and weight is in kg. The response is `{ "predicted_betas": [10 floats], "mesh": "<base64 GLB>" }`. A missing, non-numeric or non-positive measurement returns 400 with the offending `fields`.

## Limitations

- The MLP was trained on 438 samples. Inputs far from the training distribution (the UI limits sliders to mean ± 3σ) give unreliable shapes.
- All 17 measurements are required.
- Accuracy hasn't been measured yet: there's no table of how far the measurements of the predicted mesh are from the input, in mm.

## License

Code: MIT (see `LICENSE`). The SMPL-X model has its own non-commercial license from MPI-IS.
