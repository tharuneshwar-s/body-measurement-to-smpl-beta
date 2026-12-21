# body-measurement-to-smpl-beta

Turn **height and weight** (plus waist, chest and hip if you know them) into a **3D body**, with every
other measurement estimated and its typical error shown. Everything runs in the browser: no server,
nothing uploaded.

**Live demo: <https://huggingface.co/spaces/Tharuneshwar/body-measurements>**

![Dragging the height, weight and waist sliders, then child mode across ages](samples/demo.gif)

- **Default body model: [Anny](https://github.com/naver/anny)** (NAVER; Apache-2.0 code, CC0 assets), so
  the demo can be published as a static site.
- **Optional SMPL-X**: works if you download the SMPL-X files yourself (see below).
- **Children (2–17)**: Anny's age-aware body, starting from CDC growth-chart medians.
- Sliders for every measurement, cm/kg or in/lb, measurement lines drawn on the body, GLB download.

## Screenshots

| Adult, waist entered | Child mode (age 9) | Female, inches / pounds |
|---|---|---|
| ![Adult male with the waist slider set; the waist loop is highlighted on the body and the results table shows each measurement with its typical error](samples/shot-adult.png) | ![Child mode at age 9, starting from CDC median height and weight, with growth-chart percentiles](samples/shot-child.png) | ![Adult female in imperial units with the hip loop highlighted](samples/shot-female-imperial.png) |

Entered measurements show how far the fitted body is from what you typed. Estimated ones show the
typical error measured on real people (below).

## Accuracy

Mean absolute error, in mm, on the measurements you **did not** enter. Measured with the shipped
JavaScript engine (`ui/scripts/evaluate.mjs`) on people held out from all training and calibration.

| You enter | ANSUR II (tape-measured, 512 people) | BodyM (3D scans, 487 people) |
|---|---:|---:|
| Height + weight | **18.5** | 26.5 |
| + waist | **19.5** | 27.7 |
| + chest + hip | **17.2** | 23.0 |
| *Old v1 MLP (previous version), given all 17* | *48.7* ¹ | — |

ANSUR II errors include the tape-measure correction the app applies. That correction is learned on ANSUR,
which measures differently from BodyM's scans, so the BodyM column is shown without it.

¹ Error of the old app's mesh on all 17 measurements it was given, 1,266 ANSUR II people
(`research/results/tables.md`, Q1): even with every measurement as input, it was further off than the
new app is on measurements it never sees.

<details>
<summary>Per measurement (ANSUR II, mm)</summary>

| Measurement | Height + weight | + waist | + chest + hip |
|---|---:|---:|---:|
| Head circumference | 13.2 | 13.0 | 13.1 |
| Neck circumference | 17.6 | 19.5 | 18.7 |
| Shoulder to crotch | 19.6 | 21.5 | 25.1 |
| Chest circumference | 29.9 | 38.5 | entered |
| Waist circumference | 38.2 | entered | entered |
| Hip circumference | 23.3 | 29.2 | entered |
| Wrist circumference | 10.8 | 10.3 | 9.7 |
| Bicep circumference | 15.9 | 18.7 | 17.3 |
| Forearm circumference | 18.6 | 19.0 | 18.4 |
| Arm length | 13.8 | 15.4 | 15.6 |
| Inside leg height | 20.1 | 20.0 | 22.2 |
| Thigh circumference | 21.5 | 22.7 | 24.9 |
| Calf circumference | 13.9 | 13.9 | 15.2 |
| Ankle circumference | 9.2 | 9.6 | 9.2 |
| Shoulder breadth | 12.7 | 21.6 | 17.6 |

</details>

**Limitations**

- Two bodies with the same height and weight can differ by several centimetres around the waist; no
  method recovers that from height and weight alone. Enter the measurements you know.
- Anny has 6 shape controls, so it can't always match every entered value exactly; the app shows the gap.
- Children: no public dataset with child circumferences exists, so child mode is checked only against CDC
  height and weight medians and is labelled approximate.
- SMPL-X mode has no tape-measure correction and no typical-error figures.

Method, model comparison (SMPL-X, Anny, MHR) and the full tables: [`research/README.md`](research/README.md).

## Run it

```bash
cd ui
npm install
npm run dev            # http://localhost:5173
```

The body model bundle (`ui/public/models/anny.bin`, 12 MB) is committed, so nothing else is needed.

### Optional: SMPL-X

SMPL-X is licensed by MPI-IS for non-commercial research and can't be redistributed, so it's never
shipped. Register at <https://smpl-x.is.tue.mpg.de>, download **SMPL-X v1.1 (NPZ)**, then either:

- **Local**: put `SMPLX_MALE.npz` and `SMPLX_FEMALE.npz` in `server/models/body_models/smplx/` (or set
  `SMPLX_MODEL_PATH`). `npm run dev`, or `python serve.py` after `npm run build`, serves them to the app
  and the **SMPL-X** button loads them directly.
- **Any deployment** (including the public demo): click **SMPL-X** and pick the two `.npz` files. They
  are read in your browser and never uploaded.

SMPL-X mode fits the 10 betas to your measurements. It uses no learned starting guess and no
tape-measure correction (both would be derived from SMPL-X), and has no child mode.

### Build and serve

```bash
cd ui && npm run build && cd ..
python serve.py        # http://127.0.0.1:8000, standard library only
```

`ui/dist/` is a static site. To deploy it as a Hugging Face **static** Space, copy `ui/dist/*` into the
Space repository (`ui/public/README.md` becomes the Space card).

## How it works

```mermaid
flowchart LR
  I[Any subset of 17 measurements<br/>+ sex, or child age] --> M[Masked MLP<br/>first guess]
  M --> F[Levenberg–Marquardt fit<br/>of Anny's 6 sliders]
  F --> C[Tape-measure correction<br/>learned on ANSUR II]
  C --> O[Body + every measurement<br/>+ typical error]
```

- **Measurements** follow [SMPL-Anthropometry](https://github.com/DavidBoja/SMPL-Anthropometry): lengths
  between landmark points, circumferences as the convex hull of a plane cut through a body part, weight
  from mesh volume. They were transferred to Anny's own mesh and checked against the SMPL-X-layout
  reference (`research/scripts/web_check.py`).
- **Fitting** happens in a Web Worker: finite-difference Jacobian on only the vertices the measurements
  read, analytic gradient for weight. A fit usually takes 0.3–0.8 s; rare hard cases take up to about 2 s.
- **The engine** (`ui/src/engine/`) mirrors the Python reference `research/bodybench/web.py`.
  `npm run check:engine` compares them.

## Repository

```
ui/                  web app (React, three.js); ui/src/engine = body model, measurements, fitting
ui/public/models/    Anny bundle generated by research/scripts/export_web.py
research/            model comparison, accuracy evaluation, bundle export
serve.py             optional local server (serves your own SMPL-X files)
```

## Licence

Code: MIT (`LICENSE`). Anny: Apache-2.0 code, CC0 assets. CDC growth charts: public domain. SMPL-X: MPI-IS
non-commercial licence, not included. The research uses BodyM (CC BY-NC 4.0) for evaluation only; nothing
in the app is trained on it.
