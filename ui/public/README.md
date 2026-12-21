---
title: Body measurements to 3D body
emoji: 📏
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: Height, weight and a few tape measurements → a 3D body
---

# Body measurements → 3D body

Enter height and weight (plus waist, chest and hip if you have them) and get a 3D body with every other
measurement estimated, each with its typical error. Runs entirely in the browser: no server, nothing uploaded.

![Dragging the height, weight and waist sliders, then child mode across ages](https://raw.githubusercontent.com/tharuneshwar-s/body-measurement-to-smpl-beta/main/samples/demo.gif)

| Adult, waist entered | Child mode (age 9) | Female, inches / pounds |
|---|---|---|
| ![Adult male with the waist loop highlighted and each measurement's typical error](https://raw.githubusercontent.com/tharuneshwar-s/body-measurement-to-smpl-beta/main/samples/shot-adult.png) | ![Child mode at age 9 with CDC percentiles](https://raw.githubusercontent.com/tharuneshwar-s/body-measurement-to-smpl-beta/main/samples/shot-child.png) | ![Adult female in imperial units with the hip loop highlighted](https://raw.githubusercontent.com/tharuneshwar-s/body-measurement-to-smpl-beta/main/samples/shot-female-imperial.png) |

## Accuracy

Mean absolute error, in mm, on the measurements you **did not** enter, measured on people held out from
all training and calibration.

| You enter | ANSUR II (tape-measured, 512 people) | BodyM (3D scans, 487 people) |
|---|---:|---:|
| Height + weight | **18.5** | 26.5 |
| + waist | **19.5** | 27.7 |
| + chest + hip | **17.2** | 23.0 |
| *Previous version (v1 MLP), given all 17* | *48.7* | — |

ANSUR II errors include the tape-measure correction the app applies; it is learned on ANSUR, so the BodyM
column is shown without it. Per-measurement figures and limitations:
[README](https://github.com/tharuneshwar-s/body-measurement-to-smpl-beta#accuracy).

## Notes

- Body model: [Anny](https://github.com/naver/anny) (NAVER; Apache-2.0 code, CC0 assets).
- Optional SMPL-X: click **SMPL-X** and pick your own `SMPLX_MALE.npz` / `SMPLX_FEMALE.npz`
  (from <https://smpl-x.is.tue.mpg.de>); they are read in your browser and never uploaded.
- Child mode (2–17) is checked only against CDC height and weight medians and is approximate.
- Method and model comparison (SMPL-X, Anny, MHR): [research write-up](https://github.com/tharuneshwar-s/body-measurement-to-smpl-beta/blob/main/research/README.md).
- Source: [GitHub](https://github.com/tharuneshwar-s/body-measurement-to-smpl-beta).
