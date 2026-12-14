# Phase 2T.7 — EDA report and dataset gate G-D (Study 2)

Generated 2026-12-14T13:51:03+00:00 by `eda/run_eda.py`. Rules: `claude/Phase2T.7_Execution_Plan.md` §4–§5.
Dataset: `dataset_training.csv` sha256 `b957100c7494…`, `dataset_holdout.csv` `ea9b2e1df943…`. RF: {'n_estimators': 300, 'min_samples_leaf': 2, 'max_features': 0.3333333333333333, 'n_jobs': -1, 'random_state': 42}.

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
| R1:cooling_total_kwh_m2 | pooled R² ≥ 0.85 | FAIL | PASS | R² 0.927 |
| R2:cooling_total_kwh_m2 | design skill ≥ 0.7 | FAIL | PASS | skill 0.740 (within-station R² mean 0.718, lowest 0.609 at diyatalawa) |
| R1:eui_kwh_m2 | pooled R² ≥ 0.85 | FAIL | PASS | R² 0.928 |
| R2:eui_kwh_m2 | design skill ≥ 0.7 | FAIL | PASS | skill 0.736 (within-station R² mean 0.713, lowest 0.603 at nuwara_eliya) |
| R1:peak_cooling_w_m2 | pooled R² ≥ 0.85 | FAIL | PASS | R² 0.865 |
| R2:peak_cooling_w_m2 | design skill ≥ 0.7 | FAIL | PASS | skill 0.759 (within-station R² mean 0.744, lowest 0.618 at nuwara_eliya) |
| R3:lighting_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.914, design skill 0.914 |
| R3:zone_cooling_core_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.967, design skill 0.896 |
| R3:zone_cooling_south_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.915, design skill 0.771 |
| R3:zone_cooling_east_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.900, design skill 0.769 |
| R3:zone_cooling_north_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.891, design skill 0.759 |
| R3:zone_cooling_west_kwh_m2 | pooled R² ≥ 0.85 | WARN | PASS | R² 0.892, design skill 0.743 |

## Baseline model: 5-fold CV grouped by design_id

`r2` = pooled R² over all 4,000 runs. `station_only_r2` = R² of a 'model' that only knows the station average (how much of the spread is just the station). `design_skill` = 1 − SSE(model) / SSE(station average): the share of the design-driven differences the model explains (the main mark). `cv_rmse` = RMSE / mean.

| target | r2 | station_only_r2 | design_skill | within_r2_mean | within_r2_min | worst_station | mae | rmse | cv_rmse |
|---|---|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 0.927 | 0.719 | 0.740 | 0.718 | 0.609 | diyatalawa | 8.521 | 11.502 | 0.092 |
| eui_kwh_m2 | 0.928 | 0.728 | 0.736 | 0.713 | 0.603 | nuwara_eliya | 8.398 | 11.335 | 0.067 |
| peak_cooling_w_m2 | 0.865 | 0.440 | 0.759 | 0.744 | 0.618 | nuwara_eliya | 5.906 | 7.895 | 0.110 |
| lighting_kwh_m2 | 0.914 | 0.000 | 0.914 | 0.914 | 0.908 | colombo | 0.229 | 0.356 | 0.029 |
| zone_cooling_core_kwh_m2 | 0.967 | 0.687 | 0.896 | 0.878 | 0.795 | diyatalawa | 4.060 | 5.970 | 0.057 |
| zone_cooling_south_kwh_m2 | 0.915 | 0.630 | 0.771 | 0.760 | 0.662 | nuwara_eliya | 13.949 | 18.256 | 0.121 |
| zone_cooling_east_kwh_m2 | 0.900 | 0.567 | 0.769 | 0.762 | 0.682 | nuwara_eliya | 16.871 | 22.137 | 0.133 |
| zone_cooling_north_kwh_m2 | 0.891 | 0.549 | 0.759 | 0.754 | 0.658 | nuwara_eliya | 16.680 | 21.529 | 0.134 |
| zone_cooling_west_kwh_m2 | 0.892 | 0.580 | 0.743 | 0.735 | 0.645 | nuwara_eliya | 16.495 | 21.913 | 0.138 |

### Within-station R² (primary targets; stations hottest first)

| climate_key | cooling_total_kwh_m2 | eui_kwh_m2 | peak_cooling_w_m2 |
|---|---|---|---|
| trincomalee | 0.784 | 0.786 | 0.794 |
| hambantota | 0.809 | 0.804 | 0.811 |
| batticaloa | 0.766 | 0.760 | 0.784 |
| jaffna | 0.761 | 0.758 | 0.770 |
| colombo | 0.766 | 0.760 | 0.795 |
| ratnapura | 0.659 | 0.652 | 0.785 |
| galle | 0.791 | 0.788 | 0.779 |
| kandy | 0.626 | 0.617 | 0.685 |
| diyatalawa | 0.609 | 0.604 | 0.622 |
| nuwara_eliya | 0.609 | 0.603 | 0.618 |

### Random 80/20 split vs grouped CV (anchor leakage gap)

| target | r2_grouped | design_skill_grouped | r2_random | design_skill_random | r2_gap | skill_gap |
|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 0.927 | 0.740 | 0.945 | 0.799 | 0.018 | 0.058 |
| eui_kwh_m2 | 0.928 | 0.736 | 0.948 | 0.802 | 0.020 | 0.066 |
| peak_cooling_w_m2 | 0.865 | 0.759 | 0.903 | 0.823 | 0.038 | 0.064 |
| lighting_kwh_m2 | 0.914 | 0.914 | 0.927 | 0.927 | 0.012 | 0.012 |
| zone_cooling_core_kwh_m2 | 0.967 | 0.896 | 0.977 | 0.923 | 0.010 | 0.027 |
| zone_cooling_south_kwh_m2 | 0.915 | 0.771 | 0.934 | 0.823 | 0.019 | 0.052 |
| zone_cooling_east_kwh_m2 | 0.900 | 0.769 | 0.917 | 0.823 | 0.017 | 0.054 |
| zone_cooling_north_kwh_m2 | 0.891 | 0.759 | 0.916 | 0.811 | 0.025 | 0.052 |
| zone_cooling_west_kwh_m2 | 0.892 | 0.743 | 0.914 | 0.796 | 0.022 | 0.053 |

### Learning curve (for the decision rule)

| fraction | n_designs | n_rows | target | design_skill | r2 |
|---|---|---|---|---|---|
| 0.400 | 1240 | 1519 | cooling_total_kwh_m2 | 0.626 | 0.899 |
| 0.400 | 1240 | 1519 | eui_kwh_m2 | 0.626 | 0.902 |
| 0.400 | 1240 | 1519 | peak_cooling_w_m2 | 0.621 | 0.797 |
| 0.700 | 2170 | 2800 | cooling_total_kwh_m2 | 0.715 | 0.920 |
| 0.700 | 2170 | 2800 | eui_kwh_m2 | 0.711 | 0.921 |
| 0.700 | 2170 | 2800 | peak_cooling_w_m2 | 0.734 | 0.853 |
| 1.000 | 3100 | 4000 | cooling_total_kwh_m2 | 0.740 | 0.927 |
| 1.000 | 3100 | 4000 | eui_kwh_m2 | 0.736 | 0.928 |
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

### Held-out stations: climate inputs inside the training range (descriptive, E1)

Share of holdout rows whose 4 AC-hour climate indices lie inside the training min-max (1.0 = every held-out station is an interpolation case).

| batch | rows | min_share_inside | input_least_inside |
|---|---|---|---|
| holdout_both | 60 | 1.000 | ac_enth_excess |
| holdout_id | 200 | 1.000 | ac_enth_excess |
| holdout_ood | 300 | 1.000 | ac_enth_excess |

## SHAP: share of mean |SHAP| by input group

| target | climate | geometry | opaque_envelope | glazing | window_area | shading | orientation |
|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 55.9% | 13.1% | 14.9% | 11.7% | 2.9% | 1.1% | 0.4% |
| eui_kwh_m2 | 56.6% | 12.2% | 15.2% | 11.8% | 2.8% | 1.1% | 0.4% |
| peak_cooling_w_m2 | 41.8% | 21.4% | 20.7% | 11.1% | 3.0% | 1.5% | 0.5% |
| lighting_kwh_m2 | 0.7% | 66.7% | 1.4% | 24.8% | 4.3% | 1.8% | 0.3% |
| zone_cooling_core_kwh_m2 | 58.8% | 15.0% | 23.6% | 1.2% | 0.6% | 0.6% | 0.1% |
| zone_cooling_south_kwh_m2 | 48.0% | 4.2% | 4.8% | 16.6% | 16.6% | 4.6% | 5.2% |
| zone_cooling_east_kwh_m2 | 43.9% | 4.8% | 5.2% | 16.8% | 18.0% | 5.1% | 6.2% |
| zone_cooling_north_kwh_m2 | 42.5% | 5.0% | 4.9% | 19.2% | 16.8% | 3.7% | 8.0% |
| zone_cooling_west_kwh_m2 | 45.1% | 4.7% | 5.1% | 18.2% | 15.3% | 3.2% | 8.3% |

## Largest out-of-fold errors (top 5 per primary target; all 20 in top_residuals.csv)

| target | run_id | y | yhat | abs_err | sim_n_floors | unmet_cool_h | outlier_targets | band_exception |
|---|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | main_B2093_kandy | 221.733 | 132.989 | 88.744 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| eui_kwh_m2 | main_B2093_kandy | 261.400 | 174.601 | 86.799 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| cooling_total_kwh_m2 | main_B1671_jaffna | 270.457 | 186.089 | 84.368 | 3 | 41.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2 |  |
| eui_kwh_m2 | main_B1671_jaffna | 310.000 | 226.148 | 83.852 | 3 | 41.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2 |  |
| cooling_total_kwh_m2 | main_B0638_diyatalawa | 150.080 | 82.016 | 68.064 | 2 | 31.330 | cooling_total_kwh_m2;eui_kwh_m2 |  |
| eui_kwh_m2 | main_B0638_diyatalawa | 189.161 | 121.799 | 67.362 | 2 | 31.330 | cooling_total_kwh_m2;eui_kwh_m2 |  |
| peak_cooling_w_m2 | main_B1671_jaffna | 163.805 | 99.098 | 64.707 | 3 | 41.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2 |  |
| eui_kwh_m2 | main_B0942_galle | 309.347 | 244.783 | 64.564 | 1 | 20.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| cooling_total_kwh_m2 | main_B0942_galle | 267.179 | 202.781 | 64.398 | 1 | 20.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| peak_cooling_w_m2 | main_B2093_kandy | 157.252 | 94.388 | 62.864 | 1 | 15.330 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| eui_kwh_m2 | main_B1714_jaffna | 271.067 | 212.721 | 58.346 | 2 | 35.830 |  |  |
| cooling_total_kwh_m2 | main_B1714_jaffna | 231.890 | 173.970 | 57.920 | 2 | 35.830 |  |  |
| peak_cooling_w_m2 | main_B0851_diyatalawa | 111.967 | 70.015 | 41.952 | 1 | 12.500 | peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| peak_cooling_w_m2 | main_B0942_galle | 156.613 | 115.495 | 41.118 | 1 | 20.670 | cooling_total_kwh_m2;eui_kwh_m2;peak_cooling_w_m2;zone_cooling_core_kwh_m2 |  |
| peak_cooling_w_m2 | main_B0638_diyatalawa | 94.101 | 54.424 | 39.677 | 2 | 31.330 | cooling_total_kwh_m2;eui_kwh_m2 |  |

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
