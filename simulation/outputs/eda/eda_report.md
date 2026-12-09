# Phase 2T.7 — EDA report and dataset gate G-D (Study 2)

Generated 2026-12-09T16:36:47+00:00 by `eda/run_eda.py`. Rules: `claude/Phase2T.7_Execution_Plan.md` §4–§5.
Dataset: `dataset_training.csv` sha256 `806943b122be…`, `dataset_holdout.csv` `3f69f2428b03…`. RF: {'n_estimators': 300, 'min_samples_leaf': 2, 'max_features': 0.3333333333333333, 'n_jobs': -1, 'random_state': 42}.

## Gate and decision

- **Gate G-D: GO**
- **Decision: GO**: all checks pass
- Rule: Option C (Study 1 plan 2.8 §5.1; kept for Study 2 by 2T7-D3, 9 Dec 2026). Failed checks: none

## Checks

| id | check | severity | status | detail |
|---|---|---|---|---|
| G0 | data loaded via load_dataset (sha256 verified) | FAIL | PASS | training 4000 rows, holdout 560 rows (expected 4000, 560) |
| G1 | assembly gate GO and 2T.6 campaign GO (P4) | FAIL | PASS | assembly gate GO; P4 PASS |
| C1 | input uniformity per station (KS / chi2) | WARN | PASS | 0/230 (input, station) pairs with p < 0.01; min p 1 |
| C2 | design-input independence per station | WARN | PASS | max |rho| 0.033 (n_floors ~ wall_u_value, nuwara_eliya); limit 0.15 |
| R1:cooling_total_kwh_m2 | pooled R² ≥ 0.85 | FAIL | PASS | R² 0.926 |
| R2:cooling_total_kwh_m2 | design skill ≥ 0.7 | FAIL | PASS | skill 0.736 (within-station R² mean 0.711, lowest 0.601 at diyatalawa) |
| R1:eui_kwh_m2 | pooled R² ≥ 0.85 | FAIL | PASS | R² 0.928 |
| R2:eui_kwh_m2 | design skill ≥ 0.7 | FAIL | PASS | skill 0.734 (within-station R² mean 0.710, lowest 0.594 at diyatalawa) |
| R1:peak_cooling_w_m2 | pooled R² ≥ 0.85 | FAIL | PASS | R² 0.865 |
| R2:peak_cooling_w_m2 | design skill ≥ 0.7 | FAIL | PASS | skill 0.759 (within-station R² mean 0.740, lowest 0.584 at nuwara_eliya) |
| R3:lighting_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.909, design skill 0.909 |
| R3:zone_cooling_core_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.965, design skill 0.888 |
| R3:zone_cooling_south_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.914, design skill 0.767 |
| R3:zone_cooling_east_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.898, design skill 0.765 |
| R3:zone_cooling_north_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.888, design skill 0.751 |
| R3:zone_cooling_west_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.889, design skill 0.736 |

## Baseline model: 5-fold CV grouped by design_id

`r2` = pooled R² over all 4,000 runs. `station_only_r2` = R² of a 'model' that only knows the station average (how much of the spread is just the station). `design_skill` = 1 − SSE(model) / SSE(station average): the share of the design-driven differences the model explains (the main mark). `cv_rmse` = RMSE / mean.

| target | r2 | station_only_r2 | design_skill | within_r2_mean | within_r2_min | worst_station | mae | rmse | cv_rmse |
|---|---|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 0.926 | 0.719 | 0.736 | 0.711 | 0.601 | diyatalawa | 8.610 | 11.608 | 0.093 |
| eui_kwh_m2 | 0.928 | 0.728 | 0.734 | 0.710 | 0.594 | diyatalawa | 8.447 | 11.376 | 0.067 |
| peak_cooling_w_m2 | 0.865 | 0.440 | 0.759 | 0.740 | 0.584 | nuwara_eliya | 5.880 | 7.899 | 0.110 |
| lighting_kwh_m2 | 0.909 | 0.000 | 0.909 | 0.909 | 0.900 | diyatalawa | 0.237 | 0.367 | 0.029 |
| zone_cooling_core_kwh_m2 | 0.965 | 0.687 | 0.888 | 0.867 | 0.784 | diyatalawa | 4.192 | 6.184 | 0.059 |
| zone_cooling_south_kwh_m2 | 0.914 | 0.630 | 0.767 | 0.755 | 0.648 | nuwara_eliya | 14.007 | 18.407 | 0.122 |
| zone_cooling_east_kwh_m2 | 0.898 | 0.567 | 0.765 | 0.757 | 0.678 | nuwara_eliya | 16.962 | 22.320 | 0.134 |
| zone_cooling_north_kwh_m2 | 0.888 | 0.549 | 0.751 | 0.744 | 0.636 | nuwara_eliya | 16.902 | 21.892 | 0.136 |
| zone_cooling_west_kwh_m2 | 0.889 | 0.580 | 0.736 | 0.728 | 0.619 | nuwara_eliya | 16.651 | 22.175 | 0.140 |

### Within-station R² (primary targets; stations hottest first)

| climate_key | cooling_total_kwh_m2 | eui_kwh_m2 | peak_cooling_w_m2 |
|---|---|---|---|
| batticaloa | 0.768 | 0.773 | 0.796 |
| jaffna | 0.768 | 0.762 | 0.782 |
| trincomalee | 0.784 | 0.781 | 0.800 |
| colombo | 0.769 | 0.765 | 0.806 |
| hambantota | 0.800 | 0.802 | 0.802 |
| galle | 0.781 | 0.778 | 0.768 |
| ratnapura | 0.629 | 0.626 | 0.792 |
| kandy | 0.605 | 0.612 | 0.673 |
| diyatalawa | 0.601 | 0.594 | 0.601 |
| nuwara_eliya | 0.608 | 0.602 | 0.584 |

### Random 80/20 split vs grouped CV (anchor leakage gap)

| target | r2_grouped | design_skill_grouped | r2_random | design_skill_random | r2_gap | skill_gap |
|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 0.926 | 0.736 | 0.946 | 0.801 | 0.020 | 0.065 |
| eui_kwh_m2 | 0.928 | 0.734 | 0.946 | 0.795 | 0.018 | 0.061 |
| peak_cooling_w_m2 | 0.865 | 0.759 | 0.900 | 0.818 | 0.035 | 0.059 |
| lighting_kwh_m2 | 0.909 | 0.909 | 0.925 | 0.924 | 0.016 | 0.016 |
| zone_cooling_core_kwh_m2 | 0.965 | 0.888 | 0.975 | 0.916 | 0.010 | 0.028 |
| zone_cooling_south_kwh_m2 | 0.914 | 0.767 | 0.932 | 0.817 | 0.018 | 0.050 |
| zone_cooling_east_kwh_m2 | 0.898 | 0.765 | 0.913 | 0.814 | 0.015 | 0.049 |
| zone_cooling_north_kwh_m2 | 0.888 | 0.751 | 0.915 | 0.809 | 0.028 | 0.058 |
| zone_cooling_west_kwh_m2 | 0.889 | 0.736 | 0.912 | 0.793 | 0.023 | 0.057 |

### Learning curve (for the decision rule)

| fraction | n_designs | n_rows | target | design_skill | r2 |
|---|---|---|---|---|---|
| 0.400 | 1240 | 1519 | cooling_total_kwh_m2 | 0.617 | 0.897 |
| 0.400 | 1240 | 1519 | eui_kwh_m2 | 0.615 | 0.900 |
| 0.400 | 1240 | 1519 | peak_cooling_w_m2 | 0.616 | 0.794 |
| 0.700 | 2170 | 2800 | cooling_total_kwh_m2 | 0.709 | 0.918 |
| 0.700 | 2170 | 2800 | eui_kwh_m2 | 0.708 | 0.920 |
| 0.700 | 2170 | 2800 | peak_cooling_w_m2 | 0.734 | 0.853 |
| 1.000 | 3100 | 4000 | cooling_total_kwh_m2 | 0.736 | 0.926 |
| 1.000 | 3100 | 4000 | eui_kwh_m2 | 0.734 | 0.928 |
| 1.000 | 3100 | 4000 | peak_cooling_w_m2 | 0.759 | 0.865 |

## Coverage

- C1: 0/230 (input, station) pairs with p < 0.01; min p 1
- C2: max |rho| 0.033 (n_floors ~ wall_u_value, nuwara_eliya); limit 0.15

### Holdout inputs inside the training range (descriptive, E1)

| batch | rows | min_share_inside | input_least_inside |
|---|---|---|---|
| holdout_both | 60 | 1.000 | floor_area |
| holdout_id | 200 | 1.000 | floor_area |
| holdout_ood | 300 | 1.000 | floor_area |

## SHAP: share of mean |SHAP| by input group

| target | climate | geometry | opaque_envelope | glazing | window_area | shading | orientation |
|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 56.4% | 12.9% | 14.7% | 11.6% | 2.8% | 1.1% | 0.4% |
| eui_kwh_m2 | 57.0% | 12.0% | 15.1% | 11.6% | 2.8% | 1.1% | 0.4% |
| peak_cooling_w_m2 | 42.3% | 20.9% | 20.6% | 11.1% | 3.0% | 1.6% | 0.5% |
| lighting_kwh_m2 | 1.0% | 66.2% | 1.4% | 24.8% | 4.4% | 1.9% | 0.3% |
| zone_cooling_core_kwh_m2 | 59.2% | 14.8% | 23.2% | 1.2% | 0.6% | 0.7% | 0.2% |
| zone_cooling_south_kwh_m2 | 48.4% | 4.2% | 4.7% | 16.5% | 16.3% | 4.7% | 5.3% |
| zone_cooling_east_kwh_m2 | 44.2% | 4.9% | 5.1% | 16.9% | 17.6% | 5.1% | 6.1% |
| zone_cooling_north_kwh_m2 | 42.8% | 4.9% | 5.1% | 19.0% | 16.5% | 3.7% | 8.0% |
| zone_cooling_west_kwh_m2 | 45.6% | 4.7% | 5.2% | 18.1% | 15.0% | 3.2% | 8.2% |

## Largest out-of-fold errors (top 5 per primary target; all 20 in top_residuals.csv)

| target | run_id | y | yhat | abs_err | sim_n_floors | unmet_cool_h | outlier_targets | band_exception |
|---|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | main_B2093_kandy | 221.733 | 131.012 | 90.721 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| eui_kwh_m2 | main_B2093_kandy | 261.400 | 173.022 | 88.378 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| eui_kwh_m2 | main_B1671_jaffna | 310.000 | 225.925 | 84.075 | 3 | 41.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2 |  |
| cooling_total_kwh_m2 | main_B1671_jaffna | 270.457 | 187.191 | 83.266 | 3 | 41.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2 |  |
| cooling_total_kwh_m2 | main_B0638_diyatalawa | 150.080 | 80.453 | 69.627 | 2 | 31.330 | cooling_total_kwh_m2;eui_kwh_m2 |  |
| cooling_total_kwh_m2 | main_B0942_galle | 267.179 | 200.375 | 66.804 | 1 | 20.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| eui_kwh_m2 | main_B0638_diyatalawa | 189.161 | 122.549 | 66.612 | 2 | 31.330 | cooling_total_kwh_m2;eui_kwh_m2 |  |
| eui_kwh_m2 | main_B0942_galle | 309.347 | 243.662 | 65.685 | 1 | 20.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| peak_cooling_w_m2 | main_B1671_jaffna | 163.805 | 99.745 | 64.060 | 3 | 41.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2 |  |
| peak_cooling_w_m2 | main_B2093_kandy | 157.252 | 95.043 | 62.209 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| cooling_total_kwh_m2 | main_B2011_kandy | 199.690 | 139.533 | 60.157 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;zone_cooling_east_kwh_m2 |  |
| eui_kwh_m2 | main_B1714_jaffna | 271.067 | 211.453 | 59.614 | 2 | 35.830 |  |  |
| peak_cooling_w_m2 | main_B1142_galle | 152.668 | 105.768 | 46.900 | 1 | 10.500 | peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| peak_cooling_w_m2 | main_B0942_galle | 156.613 | 109.782 | 46.831 | 1 | 20.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| peak_cooling_w_m2 | main_B0851_diyatalawa | 111.967 | 68.578 | 43.389 | 1 | 12.500 | peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |

Each must be physically explainable; record the explanation in the 2T.7 plan.

## Figures

- `figures/F01_targets_by_station.png` / `.pdf`
- `figures/F02_input_histograms.png` / `.pdf`
- `figures/F03_input_correlation.png` / `.pdf`
- `figures/F04_climate_space.png` / `.pdf`
- `figures/F05_target_correlation.png` / `.pdf`
- `figures/F06_input_target_spearman.png` / `.pdf`
- `figures/F07_rf_parity.png` / `.pdf`
- `figures/F08_shap_groups.png` / `.pdf`
- `figures/F09_shap_by_station.png` / `.pdf`
- `figures/F10_learning_curve.png` / `.pdf`
- `figures/F11_shap_features.png` / `.pdf`

## Environment

```
{
  "python": "3.13.9",
  "platform": "macOS-26.6.2-arm64-arm-64bit-Mach-O",
  "numpy": "2.5.3",
  "pandas": "3.0.6",
  "scipy": "1.18.1",
  "scikit-learn": "1.9.1",
  "shap": "0.52.0",
  "matplotlib": "3.11.2"
}
```
