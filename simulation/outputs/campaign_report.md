# Campaign QA report (Study 2)

Generated 2026-12-08 18:26 by `runner/campaign_report.py` from `samples_main.csv` → `main/`, `samples_holdout.csv` → `holdout/`. Stations (hottest first): Batticaloa, Jaffna, Mannar, Trincomalee, Colombo, Hambantota, Galle, Kurunegala, Ratnapura, Kandy, Badulla, Diyatalawa, Nuwara Eliya. Rules: `claude/Phase2T.6_Execution_Plan.md`.

**Gate 2T.6 → 2T.7: GO**

| check | status |
|---|---|
| C. Completeness and target validity | **PASS** |
| A. Anchor integrity | **PASS** |
| V. Version consistency | **PASS** |
| R. Reliability (EnergyPlus messages) | **PASS** |
| P. Physics by station | **PASS** |
| D. Direction of effects | **PASS** |
| K. Peak rule | **PASS** |
| H. Test-set coverage | **INFO** |
| M. Diagnostics | **INFO** |
| S. Reproducibility | **PASS** |
| T. Runtime and disk | **INFO** |

## C. Completeness and target validity — PASS

| batch | station | expected | ok | parsed | failed | build error | not run |
|---|---|---|---|---|---|---|---|
| holdout_both | Mannar | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_both | Kurunegala | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_both | Badulla | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Batticaloa | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Jaffna | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Trincomalee | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Colombo | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Hambantota | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Galle | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Ratnapura | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Kandy | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Diyatalawa | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_id | Nuwara Eliya | 20 | 20 | 20 | 0 | 0 | 0 |
| holdout_ood | Mannar | 100 | 100 | 100 | 0 | 0 | 0 |
| holdout_ood | Kurunegala | 100 | 100 | 100 | 0 | 0 | 0 |
| holdout_ood | Badulla | 100 | 100 | 100 | 0 | 0 | 0 |
| main | Batticaloa | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Jaffna | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Trincomalee | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Colombo | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Hambantota | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Galle | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Ratnapura | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Kandy | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Diyatalawa | 400 | 400 | 400 | 0 | 0 | 0 |
| main | Nuwara Eliya | 400 | 400 | 400 | 0 | 0 | 0 |

Floors (decision 2T6-D1):
- holdout_both: 60/60 parsed (floor 59)
- holdout_id: 200/200 parsed (floor 198)
- holdout_ood: 300/300 parsed (floor 297, ≥ 97 per station)
- main: 4000/4000 parsed (floor 3960, ≥ 390 per station)

## A. Anchor integrity — PASS

- training stations: 100 anchors, 10–10 stations each; complete: **100/100**
- held-out stations: 100 anchors, 3–3 stations each; complete: **100/100**
- Anchors whose inputs differ between stations: **0**

Incomplete anchors stay in the data (cross-validation by `design_id` copes with gaps); an anchor that is not the same design everywhere would break the new-station test.

## V. Version consistency — PASS

| batch | sessions | operation file | git commit | EnergyPlus | samples = manifest |
|---|---|---|---|---|---|
| main | 2 | base | b701fc389 | EnergyPlus-24-1-0 | yes |
| holdout | 2 | base | b701fc389 | EnergyPlus-24-1-0 | yes |

- Runs parsed with another operation file: **0**
- EnergyPlus version in the results: 24.1.0

No problems: one operation file, one code version, one EnergyPlus.

## R. Reliability (EnergyPlus messages) — PASS

- .err files parsed: 4560; clean (no severe, only benign warnings): 4560
- Fatal: **0**; runs with severe errors: **0**
- Runs that needed a retry: 0
- Baseline (Study 2 pilot) message categories: unused_construction
- Unmet cooling (occupied hours): median 2.7, max 46.5 (`main_B0012_batticaloa`); runs > 10 h: 1638; runs > 300 h (ASHRAE 90.1 limit): **0**

## P. Physics by station — PASS

- Plausibility bands (all runs): all inside, except the accepted runs below: EUI 40–400; total cooling 15–350; operating peak 15–250; latent share 0.18–0.44 at stations with mean dry-bulb ≥ 27 °C
- **Accepted exception:** total cooling: 2 runs between 10 and 15 accepted (`main_A038_nuwara_eliya` 12.0, `holdout_id_C156_nuwara_eliya` 11.9) — 2T6-D6: best-case single-storey designs at the coolest station (light roof, low-SHGC glass); real physics, kept in the dataset
- Nuwara Eliya (lowest CDD10) has the lowest total cooling for **100/100** anchors
- Anchors, total cooling vs CDD10 across stations: median ρ +0.88, min +0.77 (screen: median ≥ 0.8)
- Median anchor cooling by station: Batticaloa 151 > Jaffna 151 > Galle 149 > Trincomalee 148 > Hambantota 145 > Colombo 142 > Ratnapura 122 > Kandy 107 > Diyatalawa 71 > Nuwara Eliya 48
- Heating (diagnostic): max 0.25 kWh/m²·yr (`main_B2305_nuwara_eliya`; limit 1)

Median [5th–95th percentile] per station (ordered by CDD10, hottest first):

| station | role | n | total cooling (kWh/m²·yr) | EUI (kWh/m²·yr) | operating peak (W/m²) | lighting (kWh/m²·yr) |
|---|---|---|---|---|---|---|
| Batticaloa | training | 420 | 147.0 [118.6–206.9] | 190.3 [163.4–249.7] | 79.1 [62.1–119.8] | 12.7 [9.9–13.9] |
| Jaffna | training | 420 | 148.8 [121.1–203.7] | 192.3 [165.8–245.9] | 80.7 [64.3–119.2] | 12.7 [9.9–13.9] |
| Mannar | holdout | 120 | 149.2 [120.6–199.9] | 193.2 [164.3–243.4] | 79.3 [59.5–115.0] | 12.7 [9.9–13.8] |
| Trincomalee | training | 420 | 145.7 [116.0–197.6] | 189.1 [160.7–239.9] | 80.4 [61.3–119.3] | 12.8 [10.1–13.9] |
| Colombo | training | 420 | 139.9 [112.7–192.4] | 183.3 [156.8–233.7] | 74.9 [57.7–112.7] | 12.8 [9.8–13.9] |
| Hambantota | training | 420 | 144.5 [117.9–194.7] | 187.8 [162.4–237.5] | 76.6 [60.3–113.4] | 12.7 [10.0–14.1] |
| Galle | training | 420 | 148.0 [118.3–201.3] | 191.1 [163.3–244.0] | 71.6 [56.0–107.0] | 12.7 [10.1–14.1] |
| Kurunegala | holdout | 120 | 129.1 [103.0–173.2] | 172.2 [147.6–215.9] | 70.3 [52.8–101.4] | 12.7 [9.9–13.9] |
| Ratnapura | training | 420 | 122.5 [98.0–153.5] | 166.3 [142.3–197.0] | 70.5 [56.3–98.6] | 12.7 [10.1–14.0] |
| Kandy | training | 420 | 105.0 [80.3–144.0] | 148.9 [123.8–186.2] | 61.4 [45.8–92.5] | 12.8 [9.9–14.0] |
| Badulla | holdout | 120 | 91.4 [63.8–121.6] | 135.3 [108.4–165.7] | 55.1 [39.4–79.6] | 12.7 [9.9–13.9] |
| Diyatalawa | training | 420 | 70.0 [43.6–98.9] | 113.6 [87.5–142.4] | 47.0 [33.5–73.1] | 12.8 [10.1–14.1] |
| Nuwara Eliya | training | 420 | 47.0 [23.7–72.8] | 90.8 [67.5–116.0] | 39.6 [28.9–63.7] | 12.8 [10.0–14.1] |

## D. Direction of effects — PASS

Spearman ρ per training station on the main batch (n = 400–400 per station; 1–2-storey subset ≈ 40 %). **Bold** = tier 1, required at every station: expected sign and |ρ| ≥ 0.3 (FAIL). *Italic* = tier 2: WARN only if the sign is significantly wrong (|ρ| ≥ 2 standard errors, ✗); ✓ = expected sign and significant. Plain = rule does not apply at that station; 'n = …' = fewer than 30 runs in the subset, not judged.

| target | input | exp. | designs | Batticaloa | Jaffna | Trincomalee | Colombo | Hambantota | Galle | Ratnapura | Kandy | Diyatalawa | Nuwara Eliya |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| total cooling | shgc_x_wwr | + | all | **+0.44** | **+0.47** | **+0.46** | **+0.44** | **+0.48** | **+0.46** | **+0.54** | **+0.53** | **+0.58** | **+0.55** |
| operating peak | shgc_x_wwr | + | all | **+0.38** | **+0.37** | **+0.35** | **+0.36** | **+0.38** | **+0.43** | **+0.41** | **+0.41** | **+0.48** | **+0.50** |
| EUI | shgc_x_wwr | + | all | **+0.44** | **+0.47** | **+0.46** | **+0.44** | **+0.48** | **+0.46** | **+0.54** | **+0.52** | **+0.57** | **+0.53** |
| total cooling | glazing_shgc | + | all | **+0.40** | **+0.43** | **+0.41** | **+0.41** | **+0.45** | **+0.42** | **+0.50** | **+0.48** | **+0.52** | **+0.49** |
| north zone cooling | wwr_north | + | all | **+0.48** | **+0.52** | **+0.45** | **+0.50** | **+0.53** | **+0.46** | **+0.52** | **+0.45** | **+0.47** | **+0.48** |
| east zone cooling | wwr_east | + | all | **+0.52** | **+0.54** | **+0.53** | **+0.52** | **+0.54** | **+0.54** | **+0.52** | **+0.51** | **+0.52** | **+0.52** |
| south zone cooling | wwr_south | + | all | **+0.51** | **+0.56** | **+0.51** | **+0.51** | **+0.52** | **+0.51** | **+0.54** | **+0.52** | **+0.50** | **+0.49** |
| west zone cooling | wwr_west | + | all | **+0.48** | **+0.48** | **+0.51** | **+0.50** | **+0.47** | **+0.51** | **+0.49** | **+0.50** | **+0.53** | **+0.48** |
| total cooling | roof_solar_absorptance | + | 1–2 storeys | **+0.69** | **+0.65** | **+0.65** | **+0.67** | **+0.72** | **+0.59** | **+0.74** | **+0.80** | **+0.77** | **+0.74** |
| lighting | vt_x_wwr | − | all | *-0.34* ✓ | *-0.34* ✓ | *-0.34* ✓ | *-0.33* ✓ | *-0.33* ✓ | *-0.32* ✓ | *-0.32* ✓ | *-0.36* ✓ | *-0.40* ✓ | *-0.39* ✓ |
| latent cooling | infiltration_q75 | + | all | *+0.77* ✓ | *+0.59* ✓ | *+0.72* ✓ | *+0.75* ✓ | *+0.74* ✓ | *+0.69* ✓ | *+0.77* ✓ | *+0.64* ✓ | *+0.41* ✓ | *+0.07* |
| total cooling | wall_solar_absorptance | + | all | *+0.10* | *+0.10* ✓ | *+0.12* ✓ | *+0.15* ✓ | *+0.14* ✓ | *+0.12* ✓ | *+0.14* ✓ | *+0.14* ✓ | *+0.12* ✓ | *+0.11* ✓ |
| total cooling | mean_overhang | − | all | *-0.05* | *-0.05* | *-0.10* ✓ | *-0.11* ✓ | *-0.09* | *-0.01* | *-0.05* | *-0.09* | *-0.07* | *-0.07* |
| total cooling | roof_u_value | + | 1–2 storeys, mean DBT ≥ 27 °C | *+0.30* ✓ | *+0.29* ✓ | *+0.32* ✓ | *+0.23* ✓ | *+0.23* ✓ | *+0.34* ✓ | +0.22 | +0.08 | +0.06 | -0.08 |

Inputs without a fixed physical direction (floor area, storeys, orientation, thermal mass, glazing U, …) are shown in the heatmap figure, not judged.

## K. Peak rule — PASS

- Runs: 4560. Peaks in the first hour the rule keeps (start-up pull-down still showing?): **18 %** (limit 50 %); per station Batticaloa 12 %, Jaffna 17 %, Mannar 42 %, Trincomalee 7 %, Colombo 17 %, Hambantota 36 %, Galle 44 %, Kurunegala 12 %, Ratnapura 1 %, Kandy 6 %, Badulla 21 %, Diyatalawa 19 %, Nuwara Eliya 14 %
- Peaks in the run-start week: **0**
- Weekday: Mon 78 %, Thu 11 %, Fri 8 %, Wed 2 %, Tue 1 %
- Hour ending: 10 3 %, 11 15 %, 12 4 %, 13 0 %, 14 0 %, 15 12 %, 16 44 %, 17 22 %
- Month: Jan 13, Feb 28, Mar 333, Apr 2718, May 637, Jun 205, Jul 404, Aug 64, Oct 3, Nov 84, Dec 71
- Raw start-up peak / operating peak: median 1.59, max 2.27

## H. Test-set coverage — INFO

**New designs at training stations** (`holdout_id`): share of runs inside the training range of the same station:

| target | inside |
|---|---|
| total cooling | 99.5% |
| EUI | 100.0% |
| operating peak | 100.0% |
| lighting | 99.5% |

**Held-out stations**: climate values vs the training range (climate indices are chosen in 3T.2; all candidates shown):

| value | training min | training max | Mannar | Kurunegala | Badulla |
|---|---|---|---|---|---|
| hdd18 | 0 | 112.5 | 0 | 0 | 0 |
| cdd10 | 3156.2 | 6730.4 | 6617.2 | 6209.6 | 4889 |
| annual_ghi | 1790.5 | 2029.9 | 1960 | 1860.6 | 1904.1 |
| mean_dbt | 18.647 | 28.439 | 28.129 | 27.013 | 23.394 |
| mean_rh | 76.76 | 85.73 | 80.78 | 78.64 | 79.88 |
| latitude | 6.0296 | 9.65 | 8.983 | 7.467 | 6.983 |
| mean_wind | 0.733 | 4.403 | 3.283 | 1.469 | 1.201 |
| mean_dew_point | 15.377 | 24.65 | 24.42 | 22.679 | 19.38 |
| mean_daily_range | 3.657 | 8.437 | 4.128 | 8.183 | 8.149 |
| cdh24 | 433.8 | 38984.2 | 36224.7 | 27496 | 8921 |
| cdh26 | 14.5 | 22589.8 | 19789.6 | 15493.6 | 3896 |
| diffuse_fraction | 0.2956 | 0.3519 | 0.315 | 0.3371 | 0.3211 |

**Anchors at held-out stations** (`holdout_ood`): share of runs inside the same design's range over the training stations:

| station | total cooling | EUI | operating peak | lighting |
|---|---|---|---|---|
| Badulla | 100% | 100% | 100% | 100% |
| Kurunegala | 100% | 100% | 100% | 100% |
| Mannar | 99% | 99% | 100% | 100% |

**New designs at held-out stations** (`holdout_both`): share inside the pooled training range: total cooling 100%, EUI 100%, operating peak 100%, lighting 100%

Values outside the training range make that part of the test an extrapolation; Phase 3T reports the three test sets separately (RQ1).

## M. Diagnostics — INFO

| station | latent share (median) | RH mean % (median) | cooling outside AC hours (max %) | dimming multiplier (median) | lighting variation | unmet cooling h (median / max) |
|---|---|---|---|---|---|---|
| Batticaloa | 0.29 | 46.9 | 0.000 | 0.68 | 9.9 % | 8.8 / 46.5 |
| Jaffna | 0.32 | 54.2 | 0.000 | 0.69 | 9.9 % | 7.2 / 42.3 |
| Mannar | 0.32 | 52.4 | 0.000 | 0.69 | 9.8 % | 6.3 / 41.5 |
| Trincomalee | 0.28 | 48.4 | 0.000 | 0.68 | 9.5 % | 5.2 / 45.8 |
| Colombo | 0.30 | 48.1 | 0.000 | 0.69 | 9.8 % | 3.5 / 43.7 |
| Hambantota | 0.32 | 53.0 | 0.000 | 0.69 | 9.7 % | 4.5 / 45.8 |
| Galle | 0.32 | 51.3 | 0.000 | 0.68 | 9.8 % | 4.9 / 46.3 |
| Kurunegala | 0.29 | 48.1 | 0.000 | 0.69 | 9.7 % | 2.4 / 41.8 |
| Ratnapura | 0.33 | 47.6 | 0.000 | 0.69 | 9.4 % | 1.6 / 42.7 |
| Kandy | 0.28 | 46.0 | 0.000 | 0.69 | 9.6 % | 1.2 / 42.2 |
| Badulla | 0.25 | 48.7 | 0.000 | 0.69 | 9.7 % | 0.3 / 42.8 |
| Diyatalawa | 0.21 | 50.5 | 0.000 | 0.69 | 9.9 % | 0.0 / 43.8 |
| Nuwara Eliya | 0.25 | 52.9 | 0.000 | 0.69 | 9.9 % | 0.1 / 40.5 |

## S. Reproducibility — PASS

- Re-simulated runs compared: **10** (needed 10); columns compared: 49 numeric + 5 peak times
- Largest relative difference: **0.00e+00** (limit 1e-09); peak times that differ: 0
- Runs: `main_B1499_hambantota`, `main_B2941_trincomalee`, `holdout_id_C032_colombo`, `holdout_id_C133_kandy`, `holdout_id_C166_ratnapura`, `holdout_ood_A020_badulla`, `holdout_ood_A077_mannar`, `holdout_both_D20_badulla`, `holdout_both_D40_kurunegala`, `holdout_both_D50_mannar`

## T. Runtime and disk — INFO

| batch | runs on disk | GB | MB/run | EnergyPlus s/run (median / p90 / max) | wall h | s/run throughput |
|---|---|---|---|---|---|---|
| main | 4000 | 5.52 | 1.38 | 16.1 / 27.4 / 39.6 | 2.39 | 2.2 |
| holdout | 560 | 0.77 | 1.38 | 13.9 / 23.3 / 26.9 | 0.28 | 1.8 |

## Figures

![fig1_targets_by_station.png](campaign_figures/fig1_targets_by_station.png)
![fig2_anchor_cooling_by_station.png](campaign_figures/fig2_anchor_cooling_by_station.png)
![fig3_input_effects_heatmap.png](campaign_figures/fig3_input_effects_heatmap.png)
![fig4_peak_timing.png](campaign_figures/fig4_peak_timing.png)
