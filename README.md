# Lane-boundary estimation from tracked road users

Reproducibility package for the manuscript

> **Robust and Calibrated Lane-Boundary Estimation from Tracked Road Users for Lane Keeping during Lane-Marking Outages**
> (under review; anonymised for double-blind review)

The code implements the snapshot estimator of the paper and every baseline. It generates the simulated scenarios and reproduces all numbers, tables and figures of the manuscript.

## Contents

| File | Purpose | Manuscript |
|---|---|---|
| `lane_from_objects.py` | Library with the closed-form mappings, the estimators, robust fusion, the scenario generator and the closed-loop simulator | Sections 2.2–2.10 |
| `run_open_loop.py` | Open-loop Monte-Carlo study: main comparison, ablation, robustness and model mismatch, gate statistics, full-Q check | Tables 2–4, Sects. 3.2–3.5 |
| `run_closed_loop.py` | Closed-loop lane keeping without markings (30 roads), camera-outage bridging (3–20 s), temporal Kalman-filter check | Tables 5–6, Sects. 3.6, 3.7, 4.3 |
| `make_figures.py` | Figures 1–7 and the verification numbers of Sect. 3.1 | Figs. 1–7, Sect. 3.1 |
| `requirements.txt` | Python dependencies | – |

## Installation

Python ≥ 3.9 is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

```bash
python run_open_loop.py          # ~2 min   -> results_static.json
python run_closed_loop.py        # ~6-10 min with 2 workers -> results_cl.json
python make_figures.py           # ~1 min   -> figs/fig1.png ... figs/fig7.png
```

Quick smoke test, which runs in about 1 minute with reduced sample sizes:

```bash
python run_open_loop.py --n-main 200 --n-sens 100
python run_closed_loop.py --quick
python make_figures.py
```

To use more cores, run `python run_closed_loop.py --workers 4`.

All random seeds are fixed in the code:
- open-loop main study: seed 1;
- robustness conditions: seed 7, with the same scenarios for every condition;
- closed-loop roads: seeds 100–129;
- outage roads: seeds 200–219;
- Kalman-filter tuning roads: seeds 200–202.

With the default settings the results match the manuscript. Run times differ between machines, but the numerical results do not.

## Method labels (code ↔ manuscript)

| Code label | Manuscript | Description |
|---|---|---|
| `B0 ego-path` / `est_B0` | EP | Ego-path extrapolation (yaw rate / speed) |
| `B1 trail-fit` / `est_B1` | TF | Classical trail fitting, ungated |
| `DOC-I` / `est_DOCI` | RD-I | Initial two-case design, case 1 only (midpoint scalar variance, Eq. 3) |
| `DOC` / `est_DOC` | RD | Initial two-case design, cases 1 and 2 |
| `TF-G`, `TF-G-CL` | TF-G, TF-G-CL | Trail channel inside the proposed framework (gated, calibrated, lane-anchored) |
| `PROP` / `est_PROP`, `PROP-OL` | P, P-OL | Proposed estimator, open-loop configuration (ego-motion curvature prior) |
| `PROP-CL` | P-CL | Proposed estimator, closed-loop configuration (road-design prior) |
| `PROP, ...` | Table 3 | Ablation variants |
| `ORACLE` | ORACLE | True lane geometry (camera with ideal detection) |
| `DR` | DR | Dead reckoning of the last camera lane (outage study) |
| `PROP-KF` | Sect. 4.3 | Temporal Kalman filter on the coefficients (negative result) |

`offset_map(..., variant)` selects the mapping:
- `"doc"`: initial design (arccos heading, original sharpness formula);
- `"atan2_origk"`: sign-consistent heading with the original sharpness formula;
- `"shift"`: lateral shift without concentric correction;
- `"corrected"`: Propositions 1–2, the default.

## Main functions in `lane_from_objects.py`

- `backpropagate(z)`: propagates a tracked state to the ego cross-section, Eq. (4a), and returns its Jacobian.
- `offset_map(delta, th, C, k, variant)`: locally concentric mapping, Eqs. (6)–(7), with its Jacobian.
- `prop_items(...)`: per-road-user fusion of the tracker-state and trail channels, Sects. 2.4–2.7.
- `info_fuse(items, prior, gate)`: information-form fusion with leave-one-out Mahalanobis gating, Eqs. (12)–(13).
- `make_static_scenario(rng, ...)`: open-loop scenario with exact parallel-curve ground truth. It also has the model-mismatch options `sig_w_gen`, `lam_gen`, `bias_sd`, `noise`, `w_range`, `no_k` and `th_scale`.
- `run_closed_loop(method, seed, ..., outage=None)`: closed-loop simulation with a kinematic bicycle, a first-order steering actuator and pure pursuit, plus optional camera outages.

Units are SI. Ego frame: x forward, y left; angles in rad. Boundary model: y(x) = a0 + a1·x + a2·x² + a3·x³, with a1 = θ, a2 = C/2 and a3 = k/6.

## Licence

MIT. See `LICENSE`.
