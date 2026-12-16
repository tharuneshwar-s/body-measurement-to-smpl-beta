# Body measurements → 3D body: SMPL-X vs Anny vs MHR on real people

This folder benchmarks three parametric body models on **real** anthropometry, so the choice of model for
the web app rests on numbers instead of claims. Every number below comes from `results/` and can be
regenerated with the scripts listed at the end.

## Setup

| | |
|---|---|
| **Body models** | SMPL-X v1.0 with 10 and 300 betas (male/female models); **MHR** LOD 1 (45 identity + 9 body-proportion scales, gender-neutral); **Anny** v0.6.2 with its 6 sliders (gender, age, muscle, weight, height, proportions), and the 6 + 254 local MakeHuman controls ("Anny-260"). |
| **Common mesh** | Anny and MHR are mapped onto the SMPL-X layout (Anny's `smplx` topology; MHR's `mhr2smplx_mapping.npz`), so **one** set of measurement definitions applies to every model. |
| **Measurements** | The 17 used by the app (SMPL-Anthropometry definitions: landmark distances, plane-cut convex-hull circumferences), plus weight = density × mesh volume. Re-implemented to be batched and differentiable; matches the reference implementation within **0.007 mm** on every circumference. |
| **Density** | Calibrated per model and sex on 512 ANSUR-train subjects (e.g. SMPL-X 979/945 kg/m³ male/female, Anny 1004/988, MHR 977/971). |
| **Real data** | **ANSUR II** (US Army 2012, 6,068 people, tape measurements by trained staff; 80/20 split by person, 1,266 test). **BodyM** (Amazon, 2,505 people, measurements taken on 3D scans; test sets A+B, 487 people; no head/neck). |
| **Children** | CDC 2000 growth charts (height and weight percentiles, ages 2–20), Anny only. |
| **Fitting** | Adam on the shape latent, loss = mean squared % error on the given measurements + Gaussian prior; 250 steps (Q1) / 150 steps (Q2). |

ANSUR's tape definitions differ from the mesh definitions for some measurements: hip = buttock
circumference, biceps and forearm are *flexed*, shoulder-to-crotch and inside leg are vertical height
differences (see `bodybench/data.py`). That mismatch is a main theme of the results.

## Q1 — How well can each model fit a real body? (all measurements given)

<img src="figures/q1_per_measurement.png" alt="Per-measurement error of the best-case fit, per model">

| Mean error over 16 lengths/circumferences | ANSUR II (n=1,266) | BodyM (n=487) | Weight error, ANSUR | People with every length within 1 cm (ANSUR) |
|---|---|---|---|---|
| v1 MLP (the app today) | **48.7 mm** | – | 13.5 kg | 0 % |
| SMPL-X β10 | 25.7 mm | 14.9 mm | 0.8 kg | 0 % |
| Anny-6 | 29.6 mm | 18.9 mm | 1.1 kg | 0 % |
| SMPL-X β300 | 4.3 mm | 2.4 mm | 0.2 kg | 12.6 % |
| MHR | 3.8 mm | 2.5 mm | 0.4 kg | 21.6 % |
| Anny-260 | 0.0 mm | 0.1 mm | 0.0 kg | 99.9 % |

<img src="figures/q1_examples.png" alt="The same two ANSUR subjects fitted by each model">

- **The current app's MLP is far off on real people**: 113 mm average error on height and 118 mm on waist.
  It stays bad whichever SMPL-X gender model decodes its betas (49–78 mm; `results/q1_v1_gender_check.json`).
  It was trained on 438 samples that don't look like ANSUR.
- **10 shape parameters aren't enough.** SMPL-X β10 and Anny-6 can't reach many real bodies even with
  every measurement given. Worst cases: chest, hip and thigh at 5–7 cm.
- **MHR and SMPL-X β300 get most measurements within about 5 mm.** The exceptions are height (both),
  arm length (SMPL-X β300, 23 mm), and thigh and ankle (MHR, about 9 mm). Under these definitions the
  16 lengths can't all agree with ANSUR's stature, so height absorbs the conflict.
- **Anny-260 matches everything to under a millimetre**, because its local controls include
  "measure-*" targets. That is the most flexibility, but it also means Q1 can't separate a good fit from
  an implausible body. The renders above show those fits still look human.

## Q2 — Fewer inputs (what users actually know)

Each method gets height + weight (+ waist, + chest + hip) and must predict the **other** measurements.
Methods: **ridge** regression trained on ANSUR (no body model, the baseline); **fit** from the prior;
**MLP** trained on synthetic bodies, alone and as the starting point for a fit; **MLP trained on ANSUR**
(Q3). "Calibrated" adds a per-measurement linear map learned on 256 ANSUR-train people, which absorbs
fixed offsets between tape and mesh definitions.

<img src="figures/q2_partial_input.png" alt="Held-out error vs number of inputs, ANSUR (calibrated) and BodyM">

Mean error on the held-out measurements (mm), best synthetic-data method per model:

| Inputs | Ridge (ANSUR-trained) | SMPL-X β10 | MHR | Anny-6 | Anny-260 |
|---|---|---|---|---|---|
| **ANSUR**, height + weight | **15.9** | 17.0 | 20.7 | 18.2 | 18.5 |
| **ANSUR**, + chest + hip | **11.6** | 13.2 | 16.7 | 17.1 | 16.1 |
| **BodyM**, height + weight | 36.2 | **22.1** | 24.8 | 24.5 | 25.0 |
| **BodyM**, + chest + hip | 34.7 | **19.6** | 21.1 | 22.4 | 21.8 |

ANSUR numbers are calibrated, BodyM numbers are raw. Uncalibrated ANSUR numbers are about 35 mm for every
body-model method; full tables are in `results/tables.md`.

- **Measurement definitions matter more than the model.** On ANSUR, calibration alone roughly halves
  the error of every body model (e.g. SMPL-X fit 36.1 → 17.3 mm). Ridge, which learns ANSUR's own
  conventions, wins there. On BodyM, measured on scans and closer to mesh definitions, the same ridge is
  the worst method (35–36 mm) and every body model beats it by 11–15 mm.
- **Height + weight alone leaves about 16–25 mm of uncertainty on everything else**, for every method.
  Your body proportions aren't in your height and weight. Adding chest + hip cuts another 1–4 mm;
  waist alone changes little (−2 to +1 mm).
- **With synthetic training, no open model beats SMPL-X β10 when inputs are few.** A strong,
  low-dimensional shape prior is what fills in the unknowns. Extra flexibility helps only when the
  measurements are given (Q1).
- **The synthetic-data MLP is a good starting guess.** "MLP + fit" uses a third fewer steps than fitting
  from scratch, and is as good or better in 22 of 24 cases (at most 0.2 mm worse in the other two). It
  helps most where the plain fit struggles (MHR on BodyM: 36.1 → 24.8 mm).

## Q3 — Synthetic vs real training data

| MLP alone, held-out error (mm) | ANSUR raw, h+w | ANSUR calibrated, h+w | BodyM raw, h+w |
|---|---|---|---|
| MHR, synthetic | 40.9 | 21.1 | **25.1** |
| MHR, trained on ANSUR fits | **16.5** | **16.1** | 35.1 |
| Anny-260, synthetic | 41.5 | 19.7 | **26.0** |
| Anny-260, trained on ANSUR fits | **16.0** | **16.0** | 36.4 |

The MLP trained on real data wins on the dataset it learned from and loses about 10 mm on a different
one: it learns ANSUR's tape conventions along with body shape. The synthetic MLP carries over between
datasets. Fitting after the real-data MLP removes most of its cross-dataset penalty (MHR on BodyM:
35.1 → 24.3 mm), but also gives back its in-dataset advantage (ANSUR calibrated: 16.1 → 20.9 mm). For
SMPL-X β10 the two training sources end up equal after calibration (17.0 vs 17.1 mm).
**Recommendation:** train on synthetic bodies, then calibrate the measurement definitions on a small
real set from the target population and tape protocol.

## Children (Anny)

<img src="figures/children_growth.png" alt="Anny's prior vs CDC growth charts">

<img src="figures/children_boys.png" alt="Anny fitted to CDC 50th-percentile boys">

- **Anny's own age model is close to real growth for boys**: median height within 3.2 cm of CDC at every
  age from 2 to 20. **Girls come out too short and light from age 12**: 4.5–8.7 cm shorter and
  1.8–5.3 kg lighter than the CDC median.
- **Matching a child of a given age and sex** (age slider fixed, height + weight given; pass = height
  within 1 cm and weight within 0.5 kg): 50th-percentile girls pass at every age, and 95th-percentile
  girls at every age except 2. **Boys don't**: from 6 to 17, Anny can't make a 50th-percentile boy light
  enough for his height (1.4–4.6 cm height error), and a 5th-percentile boy misses by up to 7.1 cm. That
  fits with Anny's prior making boys heavier than CDC at most ages (up to +5 kg).
- There's no public child dataset with circumferences here, so **this section has no mm accuracy for
  children**, only height and weight plausibility.

## Q4 — Can it run in the browser?

| Model | Shape parameters | Download (fp16) | Shape update (PyTorch CPU) | Licence allows a public site? |
|---|---|---|---|---|
| SMPL-X β10 | 10 | 0.9 MB | 0.04 ms | **No** (non-commercial, no redistribution) |
| Anny-6, native mesh | 6 | 11.1 MB | 3.4 ms | **Yes** (Apache-2.0 + CC0) |
| Anny-260, native mesh | 260 | 50.9 MB | 28.7 ms | **Yes** |
| MHR LOD 1 | 54 | 5.3 MB | 19.4 ms | **Yes** (Apache-2.0), but scales need skeleton skinning in JS |

The masked MLP exports to ONNX at 0.55–0.84 MB. Anny is a sum of blend shapes, which a vertex shader can
evaluate every frame. MHR's proportion scales go through its skeleton, so the browser would need the rig.

**Fitting speed (measured):** fitting one person (150 steps) takes 10–15 s on a GTX 1650 (38 s for
Anny-260), and 4.5 s (SMPL-X) / 11 s (MHR) on CPU. Batched, it's about 0.1–0.25 s per person. Most of
that is overhead in the generic measurement code (17 measurements on the full mesh every step).
Sub-second fits are realistic because measurements need only the few hundred vertices they touch, and
for a blend-shape model the volume is an exact cubic in the shape parameters that can be precomputed.
That isn't done yet.

## What this means for the app

1. **Replace the v1 MLP.** On real people it's the worst option measured (49 mm average, 13.5 kg weight error).
2. **Add a measurement-definition layer.** A per-measurement linear calibration to the user's tape
   protocol is worth more than any model change (about 35 → 17 mm on ANSUR).
3. **Model:** for a public, redistributable demo, **Anny** (Apache-2.0/CC0, 11 MB, shader-friendly):
   Anny-6 sliders as the prior with a *small* set of local controls for when more measurements are given.
   It matches or beats MHR on partial inputs (−2.5 to +0.7 mm) and is much easier to run in a browser.
   SMPL-X β10 is the most accurate with few inputs but can't be published.
4. **Inputs:** height and weight, then chest and hip: those two cut the error 1–4 mm, while waist alone
   barely helps. Report a per-measurement uncertainty, because with only height and weight the other
   measurements are about ±2 cm by nature.
5. **Children:** Anny is the only model that covers them. It's plausible for height, but its teenage
   girls run small and its boys stocky. Label child results as approximate.

## The web app built from this

The app (`../ui`) ships **Anny-6 on Anny's own mesh** (no SMPL-X data, no non-commercial mapping), a
masked MLP as the first guess, a Levenberg–Marquardt fit in the browser, and the ANSUR calibration.
`scripts/build_web.py` rebuilds and evaluates it; the evaluation runs the **shipped JavaScript engine**
(`ui/scripts/evaluate.mjs`) on the same Q2 people. Results in `results/web_eval.json`:

| Held-out error, mean of lengths/circumferences (mm) | ANSUR raw | ANSUR calibrated | BodyM raw |
|---|---|---|---|
| height + weight | 38.0 | **18.5** | 26.5 |
| + waist | 38.2 | **19.5** | 27.7 |
| + chest + hip | 36.2 | **17.2** | 23.0 |

- Same level as the research Anny-6 rows (calibrated 18.2 / 19.2 / 17.2 mm), so moving to the native mesh
  and the browser fitter costs nothing measurable.
- The calibration is learned on ANSUR's tape conventions, so it makes BodyM *worse* (about 38 mm): BodyM
  uses scan-based definitions. The app shows the ANSUR numbers and says so.
- The native-mesh measurements agree with the SMPL-X-layout reference within 1–2 mm for most
  circumferences; neck (≈10 mm), hip (≈9 mm), thigh and calf (≈6 mm) differ because the body parts don't
  map one-to-one (`results/web_check.json`). The calibration absorbs these fixed offsets.
- Gender is fixed to the chosen sex during the fit. Left free, it traded off against the other sliders
  and the result could jump by several centimetres between nearly identical inputs.
- Speed (one CPU core, Node): 0.24 s median and 0.5 s worst over 32 test fits (`engine-check.mjs`).
  During the evaluation, with 11 fits running in parallel, the medians were 0.4–0.65 s and the slowest
  fit 2.4 s (`timing_single_thread` in `web_eval.json`). In the browser, observed fits took 0.3–0.8 s.
- Children: started from Anny's age-conditioned sliders and fitted to the entered height and weight,
  so CDC medians are reproduced within 5 mm and 0.05 kg at every age 2–17. Their other measurements
  have no ground truth and stay approximate.

## Limitations

- ANSUR is US military personnel aged 17–58, not the general population. BodyM's measurements come from
  scans with Amazon's own definitions.
- MHR has no gender input, so it was fitted as one neutral model (its density is still calibrated per sex).
- Mapping Anny/MHR to the SMPL-X mesh adds small interpolation error. In exchange, measurement definitions
  are identical for every model.
- Q2 uses 512 ANSUR test people + 487 BodyM people (sized to the GPU budget). Q1 uses all 1,266 + 487.
- One prior weight per stage: Q1 0.003 (weak, to show the best case); Q2 1.0, chosen from a sweep on
  ANSUR-train people only (`results/tune_prior.json`).
- Weight comes from mesh volume, which includes lungs and depends on the model's rest pose.

## Reproduce

```bash
cd research
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe smplx anny mhr scipy pandas scikit-learn trimesh matplotlib roma pyyaml pillow onnx
```

Data (not committed, see `.gitignore`):

| Path | Source |
|---|---|
| `data/ansur2/ANSUR_II_{MALE,FEMALE}_Public.csv` | <https://www.openlab.psu.edu/datasets/ansur2/> |
| `data/bodym/{train,testA,testB}/*.csv` | `s3://amazon-bodym` (public, no AWS account), CC BY-NC 4.0 |
| `data/cdc/{statage,wtage}.csv` | <https://www.cdc.gov/growthcharts/data/zscore/> |
| `data/mhr/assets/` | `mhr-download-assets --lod 1 --dest data/mhr` |
| `data/anny_cache/noncommercial/` | Anny's SMPL-X topology mapping (non-commercial), downloaded automatically |
| `../server/models/body_models/smplx/` | SMPL-X from <https://smpl-x.is.tue.mpg.de> |
| `third_party/` | SMPL-Anthropometry definitions (MIT) and MHR's SMPL-X mapping (Apache-2.0) |

```bash
python scripts/check_measure.py   # measurer vs reference, timings
python scripts/tune_prior.py      # prior weight on ANSUR-train people
python scripts/run_q1.py          # ~1.5 h on a GTX 1650
python scripts/run_q2.py --prior 1.0   # ~2 h
python scripts/run_children.py
python scripts/run_browser.py
python scripts/make_report.py     # figures/ and results/tables.md
python scripts/build_web.py       # web app bundle + its evaluation (~20 min on CPU)
```

Code layout: `bodybench/measure.py` (differentiable measurements), `models.py` (SMPL-X / MHR / Anny
wrappers), `fit.py`, `mlp.py`, `data.py`, `experiment.py`, `render.py`.
