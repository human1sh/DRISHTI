# Layer 3 Context: TRDDC EDIS & NewSpace Lunar/Edge CV Alignment for `5_DRISHTI`
*Structured cross-examination brief for NotebookLM connecting `5_DRISHTI` (Chandrayaan-2 OHRC 0.25 m/px Hazard CV & A* Rover Planning) to TRDDC EDIS and Indian NewSpace R&D.*

## 1. Spaceborne Optical Geometry & Radiometric Physics (Dr. Avyarthana Ghosh — TRDDC EDIS)
- **Overlap:** Handling raw 8-bit/16-bit spaceborne sensor telemetry (PDS4 `.img` + `.xml` labels, ~1 GB strips via zero-copy `np.memmap`), explicit solar-incidence & azimuth geometry, and Lambertian photoclinometry fallback when TMC-2 DEMs are absent.
- **Interview Angle:** Explain why low-sun South Pole illumination (`CY4_MM4` at `-84.3° S`, `CY5_LUPEX_SDR` at `-89.5° S`) breaks generic RGB detectors and why explicit solar-frame directional shadow-pair baselines + False-Alarm Rate (FAR) auditing are mandatory.

## 2. Compact Edge CV & Quantization Guardrails (TRDDC EDIS / Pixxel / GalaxEye)
- **Overlap:** Designing a `64.7K`-parameter depthwise-separable U-Net (`3` solar-frame optical channels) for onboard/edge constraints, exported to **ONNX Runtime FP32 & INT8** with an automated `<= 0.02` F1/IoU drift guardrail.
- **Interview Angle:** Contrast model capacity vs. memory bandwidth on flight-grade / CPU hardware, and justify conservative `16x` max-pooling (`0.25 m -> 4.0 m/cell`) with a hard `> 15°` rover tip-over mask in safety-critical autonomy.

## 3. Leak-Free Validation & Classical Baselines
- **Overlap:** Per-strip spatial macro-block splits with held-out validation threshold calibration and fair comparison against a classical directional shadow-pair baseline + Shortest-Path vs. Hazard-Aware Safe-Path A*.
