# Final holdout test and speed (3T.7)

Scored 2026-12-21T13:08:08.380853+00:00 · commit `6245cdf9876b0c9a0549b4a6d7a188d6f63586d6` · config MD5 `75b3fdf9…` · holdout `ea9b2e1df943…` · 0.79 s · rows holdout_id 200, holdout_ood 300, holdout_both 60

## Gate G-E: **GO**

| Check | What | Status | Evidence |
|---|---|---|---|
| S0 | 2T.7 forest reproduced through the surrogate code | PASS | 3T.1 / schema 3 revision (Δ 0.000000) |
| S1 | Primary targets, design skill ≥ 0.90 (practice tests) | PASS | 3T.3–3T.4: 0.994 / 0.993 / 0.972 |
| S1c | Cooler stations, lowest within-station R² ≥ 0.80 | PASS | 3T.3: 0.94–0.98 |
| S2 | Secondary targets, design skill ≥ 0.85 | PASS | 3T.3/3T.5: lighting 0.983 |
| S5 | One-at-a-time directions vs EnergyPlus | PASS | 3T.6: 160/160, main levers 64/64 |
| S6 | Sweeps: wrong-way moves ≤ 1 % of designs | PASS | 3T.6: ≤ 0.50 % (judged cases) |
| S3 | New designs at known stations: skill ≥ 0.88, R² drop ≤ 0.03 | **PASS** | Total cooling 0.996, EUI 0.996, Peak cooling 0.964 |
| S4 | Each new station: MAPE ≤ 10 % (cooling, EUI) / 15 % (peak), ranking ρ ≥ 0.9 | **PASS** | all met |
| S7 | 90 % known-station ranges on new designs: coverage 0.85–0.95 | **PASS** | Total cooling 0.93, EUI 0.93, Peak cooling 0.92, Lighting 0.92 |
| S8 | Speed: one design ≤ 50 ms, batch ≥ 10,000 designs/s | **PASS** | 8.3 ms; 70,469 designs/s |

Rule: NO-GO on any FAIL, REVIEW on any WARN, else GO. Responses fixed before the run (3T7-D7): S3 FAIL → stop and report to the supervisor; S4 WARN → report, new-site range and climate note in the tool; S7 outside the band → report, ranges not re-tuned (above the band = conservative, expected); S8 FAIL → speed up in 3T.8 and re-time.

## S3 — new designs at known stations vs practice tests (grouped CV of the same models)

| Target | Role | Exam design skill | Practice design skill | Exam R² | Practice R² | R² drop | Lowest station R² | OK |
|---|---|---|---|---|---|---|---|---|
| Total cooling | judged | 0.996 | 0.994 | 0.9988 | 0.9983 | -0.0006 | 0.985 (diyatalawa) | yes |
| EUI | judged | 0.996 | 0.993 | 0.9988 | 0.9982 | -0.0006 | 0.983 (diyatalawa) | yes |
| Peak cooling | judged | 0.964 | 0.972 | 0.9787 | 0.9842 | +0.0055 | 0.835 (galle) | yes |
| Lighting | flag | 0.987 | 0.983 | 0.9870 | 0.9832 | -0.0038 | 0.971 (jaffna) | yes |

## S4 — new stations (each judged on its 120 designs)

| Station | Target | Bias % | MAPE % (mark) | ρ (mark) | MAE | R² | Top-10 % hit | New-site range coverage | OK |
|---|---|---|---|---|---|---|---|---|---|
| badulla | Total cooling | +1.0 | 1.5 (≤ 10) | 0.996 (≥ 0.9) | 1.36 | 0.991 | 0.92 | 1.00 | yes |
| badulla | EUI | +0.8 | 1.0 (≤ 10) | 0.996 (≥ 0.9) | 1.39 | 0.991 | 0.83 | 1.00 | yes |
| badulla | Peak cooling | +3.5 | 4.3 (≤ 15) | 0.986 (≥ 0.9) | 2.41 | 0.941 | 0.92 | 0.97 | yes |
| badulla | Lighting | +0.1 | 0.3 | 0.997 | 0.04 | 0.996 | 1.00 | 0.97 | — |
| kurunegala | Total cooling | +2.6 | 2.6 (≤ 10) | 0.997 (≥ 0.9) | 3.47 | 0.970 | 0.92 | 0.97 | yes |
| kurunegala | EUI | +2.0 | 2.0 (≤ 10) | 0.997 (≥ 0.9) | 3.44 | 0.969 | 0.83 | 0.97 | yes |
| kurunegala | Peak cooling | +8.4 | 8.3 (≤ 15) | 0.993 (≥ 0.9) | 6.13 | 0.802 | 0.83 | 0.65 | yes |
| kurunegala | Lighting | -0.1 | 0.4 | 0.997 | 0.04 | 0.997 | 1.00 | 0.97 | — |
| mannar | Total cooling | +1.2 | 1.3 (≤ 10) | 0.998 (≥ 0.9) | 1.89 | 0.992 | 1.00 | 1.00 | yes |
| mannar | EUI | +0.9 | 1.0 (≤ 10) | 0.998 (≥ 0.9) | 1.86 | 0.992 | 1.00 | 1.00 | yes |
| mannar | Peak cooling | -2.2 | 2.3 (≤ 15) | 0.996 (≥ 0.9) | 1.84 | 0.980 | 0.83 | 0.99 | yes |
| mannar | Lighting | -0.1 | 0.3 | 0.998 | 0.04 | 0.998 | 1.00 | 0.98 | — |

Same models, each training station left out in turn (3T.3/3T.4, 9 interpolation stations), for comparison:

| Target | Median |bias| % | MAPE % range | Lowest ρ |
|---|---|---|---|
| Total cooling | 1.5 | 0.8–11.4 | 0.992 |
| EUI | 1.2 | 0.7–6.7 | 0.990 |
| Peak cooling | 4.0 | 2.4–7.3 | 0.961 |
| Lighting | 0.2 | 0.6–0.9 | 0.990 |

## S7 — 90 % ranges

| Target | Coverage | Verdict | Lowest station | Mean width |
|---|---|---|---|---|
| Total cooling | 0.925 | in band | 0.80 (hambantota) | 5.49 kWh/m² |
| EUI | 0.925 | in band | 0.75 (hambantota) | 5.59 kWh/m² |
| Peak cooling | 0.920 | in band | 0.85 (batticaloa) | 7.84 W/m² |
| Lighting | 0.920 | in band | 0.85 (kandy) | 0.47 kWh/m² |

**Badulla rule (3T5-D7):** new-site range coverage at badulla — Total cooling 1.00, EUI 1.00 (mark 0.85) → **not triggered**. Action: none; the Diyatalawa miss (3T.5) stays a stated limitation.

## All three exam parts

| Exam part | Target | Design skill | R² | MAE | Bias % | MAPE % | Median ρ | Range coverage (type) |
|---|---|---|---|---|---|---|---|---|
| new designs, known stations | Total cooling | 0.996 | 0.9988 | 1.09 | +0.1 | 1.0 | 0.995 | 0.93 (standard) |
| new designs, known stations | EUI | 0.996 | 0.9988 | 1.12 | +0.1 | 0.7 | 0.994 | 0.93 (standard) |
| new designs, known stations | Peak cooling | 0.964 | 0.9787 | 1.79 | -0.1 | 2.5 | 0.981 | 0.92 (standard) |
| new designs, known stations | Lighting | 0.987 | 0.9870 | 0.09 | -0.0 | 0.7 | 0.986 | 0.92 (standard) |
| known designs, new stations | Total cooling | 0.983 | 0.9931 | 2.23 | +1.7 | 1.8 | 0.997 | 0.99 (new_site) |
| known designs, new stations | EUI | 0.983 | 0.9931 | 2.21 | +1.2 | 1.3 | 0.997 | 0.99 (new_site) |
| known designs, new stations | Peak cooling | 0.910 | 0.9406 | 3.36 | +3.0 | 4.8 | 0.994 | 0.88 (new_site) |
| known designs, new stations | Lighting | 0.999 | 0.9986 | 0.03 | -0.0 | 0.2 | 0.998 | 0.99 (new_site) |
| new designs, new stations | Total cooling | 0.988 | 0.9940 | 2.29 | +1.6 | 1.9 | 0.995 | 1.00 (new_site) |
| new designs, new stations | EUI | 0.987 | 0.9939 | 2.32 | +1.2 | 1.4 | 0.994 | 1.00 (new_site) |
| new designs, new stations | Peak cooling | 0.910 | 0.9350 | 3.96 | +2.8 | 5.7 | 0.970 | 0.83 (new_site) |
| new designs, new stations | Lighting | 0.988 | 0.9878 | 0.10 | +0.0 | 0.8 | 0.988 | 0.88 (new_site) |

## Domain check

All rows at the expected level: **True**; designs outside the design space: 0.

| Exam part | Station | Expected | Found | Rows |
|---|---|---|---|---|
| new designs, known stations | batticaloa | training | training | 20 |
| new designs, known stations | colombo | training | training | 20 |
| new designs, known stations | diyatalawa | training | training | 20 |
| new designs, known stations | galle | training | training | 20 |
| new designs, known stations | hambantota | training | training | 20 |
| new designs, known stations | jaffna | training | training | 20 |
| new designs, known stations | kandy | training | training | 20 |
| new designs, known stations | nuwara_eliya | training | training | 20 |
| new designs, known stations | ratnapura | training | training | 20 |
| new designs, known stations | trincomalee | training | training | 20 |
| known designs, new stations | badulla | new_site | new_site | 100 |
| known designs, new stations | kurunegala | new_site | new_site | 100 |
| known designs, new stations | mannar | new_site | new_site | 100 |
| new designs, new stations | badulla | new_site | new_site | 20 |
| new designs, new stations | kurunegala | new_site | new_site | 20 |
| new designs, new stations | mannar | new_site | new_site | 20 |

## Speed (timing.py)

One design through the full tool path (domain check → features → both models → ranges): median 8.3 ms (p95 8.5 ms). Batch of 100,000: 70,469 designs/s. Model load 0.45 s. About 1,951× faster than one EnergyPlus run for one design; 155,031× the parallel campaign throughput in batch.
