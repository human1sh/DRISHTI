# DRISHTI

[![DRISHTI CI](https://github.com/human1sh/DRISHTI/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/human1sh/DRISHTI/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Data: ISRO CY2 OHRC](https://img.shields.io/badge/Data-ISRO%20Chandrayaan--2%20OHRC-FF6F00?style=flat)](https://pradan.issdc.gov.in/)
[![Standard: PDS4](https://img.shields.io/badge/Standard-NASA%2FISRO%20PDS4-0B3D91?style=flat)](https://pds.nasa.gov/)
[![Edge: 425 KB ONNX | 31 FPS](https://img.shields.io/badge/Edge-425%20KB%20ONNX%20%7C%2031%20FPS-005CED?logo=onnx&logoColor=white)](assets/06_onnx_latency_and_drift.png)
[![Physics: Lommel-Seeliger + SfS](https://img.shields.io/badge/Physics-Lommel--Seeliger%20%2B%20SfS-6A1B9A?style=flat)](src/physics/photometry.py)
[![GIS: GeoJSON Ready](https://img.shields.io/badge/GIS-GeoJSON%20Ready-2E7D32?style=flat)](src/data/georef.py)

**100% Indian Lunar Data Pipeline — ISRO Chandrayaan-2 OHRC (`0.25 m/px`) Physics-Grounded Hazard Estimation & Safe Rover Planning**  
*(IIT Indore Research Tenure `<= 2024` | Motivated by ISRO BAH 2024: Chandrayaan-4 Mons Mouton `MM-4` & Chandrayaan-5 / LUPEX `Shackleton–de Gerlache Ridge`)*

`DRISHTI` is a reproducible **Photometry & Selenodesy → Lightweight Optical Estimator → Physics-Constrained Rover Autonomy** pipeline built exclusively for **ISRO Chandrayaan-2 Orbiter High Resolution Camera (OHRC, `0.25 m/px`)** PDS4 strips and co-registered **ISRO TMC-2 DTMs (`10 m/px`)** — with **zero non-ISRO data fallbacks and zero synthetic terrains**. Rather than hand-labeling polygons or inventing heavy black-box backbones, `DRISHTI` pairs Lommel–Seeliger radiative transfer, sunlit-normalized Frankot–Chellappa Shape-from-Shading (SfS), South Polar Stereographic Jacobian georeferencing, Size-Frequency Distribution (CSFD/SFD) scaling, and a tiny `64,707`-parameter embedded optical hazard estimator driving admissible A\* navigation.

---

## Research Summary

| | |
|---|---|
| **Question** | Can lunar-surface reflectance physics (Lommel–Seeliger Shape-from-Shading) plus a compact neural hazard estimator give reliable, slope-constrained rover routing from ISRO Chandrayaan-2 OHRC strips, where grazing sunlight makes ordinary vision models mistake shadows for craters? |
| **Approach** | PDS4 ingestion and polar-stereographic georeferencing; photometric slope estimation; a 64.7K-parameter solar-frame U-Net for hazards; connected-basin A* routing with a hard >15° slope wall; single-file ONNX export. |
| **Baselines & validation** | Classical directional shadow-pair baseline; 202/66/66 split; strips restricted to acquisitions before 2024-04-01 (4 CY5 LUPEX strips). |
| **Headline result** | Crater F1 0.2526 vs 0.1925 for the baseline (+31.2% relative, 1.9× crater recall). Routes: 46.0–67.7% less hazard exposure, max slope 1.52°–4.06°. ONNX FP32 at 32.22 ms (31 FPS, 425 KB), 2.82× faster than PyTorch. |
| **Limitations** | Labels are multi-cue pseudo-labels, not ground truth, so metrics measure agreement with those cues. Absolute crater F1 is modest. The 2-class obstacle macro does not beat the baseline (0.4301 vs 0.4325). Only 4 strips from one region; routes are evaluated on cached grids, not in a rover simulator. INT8 is slower than FP32 on non-VNNI CPUs. |
| **Open questions** | Validation against independently labelled hazards or lander imagery; other regions and sun geometries; calibration of the hazard probabilities; closed-loop testing in a rover simulator. |
| **Reproduce** | `make demo` (no PRADAN download required), or `pip install -r requirements.txt && pytest -v` |

---

## Full-Archive Coverage & Priority ISRO Rover Target Sites

`DRISHTI` streams full-size OHRC strips (`12,000 × ~80,000+ px`, ~1 GB/strip) via zero-copy `np.memmap` windowing across **every** Chandrayaan-2 OHRC PDS4 strip dropped into `data/raw/ohrc/`, automatically prioritizing India's upcoming and historic lunar rover landing sites:

| Tag | Official ISRO Mission Region | Target Coordinates | PRADAN Query Bounding Box |
| :--- | :--- | :---: | :---: |
| **`CY4_MM4`** | **Chandrayaan-4** Primary Sample-Return Site (**Mons Mouton MM-4**) | `-84.289° S, 32.808° E` | Lat `[-85.5, -83.0]`, Lon `[30.0, 36.0]` |
| **`CY5_LUPEX_SDR`** | **Chandrayaan-5 / LUPEX** Polar Ridge (**Shackleton–de Gerlache Ridge**) | `-89.45° S, 222.70° E` | Lat `[-90.0, -87.5]`, Lon `[0.0, 360.0]` |
| **`CY3_SHIV_SHAKTI`** | **Chandrayaan-3** Vikram/Pragyan Landing Site (**Statio Shiv Shakti**) | `-69.373° S, 32.319° E` | Lat `[-70.5, -68.5]`, Lon `[31.0, 34.0]` |
| **`GLOBAL_OHRC`** | Any additional Chandrayaan-2 OHRC strip across the imaged Moon | Auto-parsed from PDS4 XML | Global OHRC archive |

---

## Visual Highlights

### Hazard Detection: Classical Solar Baseline vs. Compact U-Net
![Baseline vs. U-Net Qualitative Comparison](assets/03_baseline_vs_unet_qualitative.png)

### Traversability Cost Map & A* Safe Rover Routing
![Traversability and A* Route](assets/05_traversability_and_astar_route.png)

### Flight-Edge ONNX Latency & Quantization Drift
![ONNX Latency and Drift](assets/06_onnx_latency_and_drift.png)
## Downloading Official Indian Lunar Data (ISRO ISSDC PRADAN)

---

Official Chandrayaan-2 OHRC PDS4 archives require a free ISSDC user login at **[chmapbrowse.issdc.gov.in](https://chmapbrowse.issdc.gov.in/)** (or `pradan.issdc.gov.in`):

1. Select **Chandrayaan-2 → OHRC → `CH2_OHR_Calibrated_Product`** (`ch2_ohr_ncp_*.zip`, `0.25 m/px` UnsignedByte PDS4 `.img` + `.xml`).
2. *(Optional)* Select **Chandrayaan-2 → TMC-2 → `CH2_TMC_Derived_DTM`** (`ch2_tmc_ndn_*_d_dtm_*.zip`, `5 m/px` DEM). When a TMC-2 DEM is absent for a strip, `DRISHTI` automatically computes relative slope via OHRC Lambertian photoclinometry.
3. Drop the downloaded `.zip` archives directly into:
   - `data/raw/ohrc/` (OHRC strips — auto-extracted on `ingest`)
   - `data/raw/tmc2/` (optional TMC-2 DEMs — auto-extracted & matched by footprint)
4. Run `python3 main.py pradan-guide` anytime for exact bounding boxes, then run `python3 main.py all`.

---

## Architecture & Key Capabilities

1. **ISRO PDS4 Multi-Strip Ingestion, Polar Stereographic Georef & Solar Audit** (`src/data/ingest.py`, `src/data/georef.py`, `src/data/audit.py`): Parses ISRO PDS4 `.xml` labels (`<isda:solar_incidence>`, `<isda:sun_azimuth>`, `Axis_Array`), skips `_b_brw_` previews, enforces the `max_acquisition_date: "2024-03-31"` tenure filter (`< 2024-04-01`), maps `(Scan, Pixel) -> South Polar Stereographic (X, Y) -> IAU:30100 (Lat, Lon)` via $O(1)$ `RegularGridInterpolator`, rotates compass azimuth into exact sensor-space sun vectors via $J^{-1}$, and co-registers `10 m/px` South Polar TMC-2 DTMs (`SensorCoRegisteredDEM`) with **sunlit-regolith $I_0$ Frankot–Chellappa SfS** over PSR stereo voids + standardized `normalize_lommel_seeliger()` sunlit albedo logging.
2. **Planetary Geology CSFD / Boulder SFD & Stage 1 Optical Hazard Estimator** (`src/physics/sfd.py`, `src/models/solar_baseline.py`, `src/models/hazard_unet.py`): Computes cumulative size-frequency power laws ($N(>D) \propto D^{-\alpha}$) directly in physical meters (`boulder SFD alpha = 2.930, R^2 = 0.9683`; `crater CSFD alpha = 1.044, R^2 = 0.9904`). Evaluates classical directional shadow-pair detection against a lightweight `64,707`-param optical estimator trained on physical multi-cue pseudo-labels (`TMC-2 DEM + SfS + DoG`), reporting **2-class Physical Obstacle Macro (`crater + boulder`)** separately alongside 3-class macro, calibration ECE (`0.03529`), and low-sun shadow FAR (`src/eval/metrics.py`).
3. **Stage 2 — Single Failsafe Route & Connected-Basin A\* Planning** (`src/planning/traversability.py`, `src/planning/landing_site.py`, `src/planning/astar.py`): Streams single-file ONNX FP32 inference (`drishti_hazard_unet_fp32.onnx`) from `np.memmap` into a conservatively max-pooled `~4.0 m/cell` cost map with a hard `> 15°` tip-over wall, guarantees connected landing-pad-to-science-target reachability (`select_connected_landing_pad` + `scipy.ndimage.label`), and outputs one failsafe GeoJSON traverse (`shortest_path` retained solely as an unconstrained detour check).
4. **Edge Deployment & Chronological Diagnostics** (`src/deploy/onnx_bench.py`, `src/viz/diagnostics.py`): Exports a self-contained single-file ONNX FP32 model (`external_data=False`) plus Dynamic INT8 with CPU benchmarking, `<= 0.02` drift guardrail, and **11 numbered chronological figures (`01_`–`11_` ordered `2021-12` → `2023-03`)**.

---

## Verified Real ISRO Chandrayaan-2 Empirical Results (`< 2024-04-01` IIT Indore Tenure)

*(All strips strictly `<= 2024-03-31` via `max_acquisition_date`; post-March 2024 strips on disk automatically skipped.)*

| Metric / Stage | Observed Result |
| :--- | :--- |
| **Audited `< 2024-04-01` Archive** | `4` calibrated `CY5_LUPEX_SDR` OHRC strips (`2021-12-28`, `2022-01-28`, `2022-01-29`, `2023-03-14`; `79,796–101,074 × 12,000 px`, `0.24–0.28 m/px`, `88.13°–90.04°` inc) + `2` South Polar TMC-2 DTMs (`2023-10-26`, `2023-11-09`, `4.0%–38.7%` stereo coverage; sunlit-$I_0$ SfS mean slopes `2.09°–6.62°`) |
| **Planetary Geology SFD (`334` tiles, `1.4492 km^2`)** | `6,634` boulders (`D ∈ [0.54, 3.33] m`): **`alpha = 2.930` (`R² = 0.9683`)** matching canonical lunar fragmentation; `506` craters (`D ∈ [2.42, 72.72] m`): `alpha = 1.044` (`R² = 0.9904`, `10 m/px` DTM rollover) |
| **Stage 1 Baseline vs. `64.7K` Optical U-Net** *(multi-cue pseudo-labels; `202/66/66` split)* | **Topographic Craters (`TMC-2 + SfS`):** U-Net achieves **`Crater F1 = 0.2526`** vs Baseline `0.1925` (**`+31.2%` relative**) & **`1.9×` Crater Recall (`0.2238` vs `0.1176`)**; **2-Class Obstacle Macro:** `0.4301` vs `0.4325` *(baseline mirrors DoG boulder labels `0.6725` vs `0.6075`)*; **3-Class Macro:** `0.5978` vs `0.6217`; **Calibration:** **`Macro ECE = 0.03529` (`3.5%`, cleaner than baseline `0.03972`)**; **Boulder Shadow FAR:** `0.00038` |
| **Stage 2 Failsafe Routes (`4/4` `< 2024-04-01` Orbits)** | Connected `1.95–2.04 km` traverses: **Detour `+0.00%` to `+2.28%`**, **Hazard Exposure Reduction `46.0%–67.7%`**, **Mean Slope Reduction `28.7%–47.9%`**, **Max Slope `1.52°–4.06° <= 15°`**, **Energy Saved `1.3%–5.4%`** (`5.67–5.97 Wh`). Strict `24 m × 24 m` SLZ grid fraction ranges `0.004%–3.13%` across polar shadows. |
| **Edge ONNX Runtime Benchmark** | PyTorch FP32 `90.83 ms` (`319.8 KB`) → **Single-file ONNX FP32 `32.22 ms` (`31.04 FPS`, `425.4 KB`, `2.82×` faster, `4e-6` diff)** → ONNX Dynamic INT8 `85.84 ms` (`217.8 KB`, `ΔF1 = 0.0023 <= 0.02`, **`guardrail_passed: true`**; FP32 stays faster on non-VNNI CPUs) |

## Quickstart

```bash
pip install -r requirements.txt
python3 main.py pradan-guide   # Print exact ISRO PRADAN bounding boxes for CY4 / CY5 / CY3
python3 main.py all            # Run full pipeline across < 2024-04-01 OHRC strips in data/raw/ohrc/
python3 main.py sfd            # Compute Crater CSFD & Boulder SFD power-law exponents in meters
python3 main.py plan --replan  # Fast SLZ + connected A* + GeoJSON re-solve over cached .npy grids
pytest -v                      # Verify 18 unit, photometry/SFD, date-cutoff, georef, A*, and ONNX tests
```
### Quick Verification (No PRADAN Download Required)
Run the end-to-end physics, U-Net, A* planning, and ONNX parity checks locally:
```bash
make demo