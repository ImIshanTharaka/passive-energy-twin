# Feature ablation (Study 2, step 3T.2)

Run 2026-12-14T14:40:26 UTC, 633 s, dataset schema 3 sha256 `b957100c7494…`, 1020 temporary fits. Untuned models (random forest = the 2T.7 forest, LightGBM = library defaults). Training split only.

Design skill = share of the differences between designs *at the same station* that the model explains. Cooler stations = diyatalawa, kandy, nuwara_eliya, ratnapura (EEBC mixed + upland zones).

## 1. Selection (3T2-D7): mean grouped-CV design skill over 3 primary targets × 2 models

| set | columns | score | cooler-station score | tied with best (±0.005) | chosen |
|---|---|---|---|---|---|
| R  raw 27 | 27 | 0.8216 | 0.6987 |  |  |
| G  + geometry | 36 | 0.8346 | 0.7017 |  |  |
| S  + sun through glass | 60 | 0.8790 | 0.7781 |  |  |
| E  + envelope, leakage | 68 | 0.9141 | 0.8219 | yes |  |
| D  + daylight | 70 | 0.9135 | 0.8166 | yes |  |
| F  + climate x building | 75 | 0.9149 | 0.8222 | yes |  |
| F - geometry | 66 | 0.9137 | 0.8173 | yes |  |
| F - sun | 51 | 0.9060 | 0.8058 |  |  |
| F - envelope | 67 | 0.9117 | 0.8125 | yes |  |
| F - daylight | 73 | 0.9156 | 0.8235 | yes | **WINNER** |

**Winner: F - daylight** (73 columns): highest score; among sets within 0.005 of the best, the higher cooler-station score, then the fewest columns.

## 2. Grouped CV — design skill (higher is better)

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 0.740 | 0.736 | 0.759 | 0.894 | 0.890 | 0.910 |
| G  + geometry | 0.763 | 0.759 | 0.781 | 0.899 | 0.892 | 0.914 |
| S  + sun through glass | 0.826 | 0.822 | 0.829 | 0.933 | 0.928 | 0.935 |
| E  + envelope, leakage | 0.868 | 0.863 | 0.903 | 0.949 | 0.947 | 0.954 |
| D  + daylight | 0.869 | 0.864 | 0.900 | 0.948 | 0.947 | 0.954 |
| F  + climate x building | 0.872 | 0.868 | 0.903 | 0.948 | 0.947 | 0.952 |
| F - geometry | 0.870 | 0.867 | 0.904 | 0.946 | 0.944 | 0.951 |
| F - sun | 0.861 | 0.858 | 0.885 | 0.945 | 0.941 | 0.946 |
| F - envelope | 0.868 | 0.863 | 0.897 | 0.946 | 0.945 | 0.952 |
| F - daylight | 0.873 | 0.870 | 0.904 | 0.947 | 0.948 | 0.952 |

## 3. Grouped CV — lowest within-station R² at the cooler stations (gate S1c mark 0.80)

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 0.609 | 0.603 | 0.618 | 0.782 | 0.767 | 0.812 |
| G  + geometry | 0.613 | 0.607 | 0.627 | 0.788 | 0.768 | 0.808 |
| S  + sun through glass | 0.717 | 0.700 | 0.704 | 0.858 | 0.843 | 0.847 |
| E  + envelope, leakage | 0.744 | 0.733 | 0.810 | 0.881 | 0.881 | 0.882 |
| D  + daylight | 0.741 | 0.732 | 0.800 | 0.877 | 0.873 | 0.877 |
| F  + climate x building | 0.743 | 0.728 | 0.817 | 0.883 | 0.876 | 0.886 |
| F - geometry | 0.737 | 0.721 | 0.819 | 0.876 | 0.858 | 0.892 |
| F - sun | 0.707 | 0.698 | 0.798 | 0.874 | 0.859 | 0.899 |
| F - envelope | 0.725 | 0.717 | 0.801 | 0.875 | 0.868 | 0.889 |
| F - daylight | 0.749 | 0.735 | 0.817 | 0.884 | 0.869 | 0.888 |

## 4. Grouped CV — pooled R²

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 0.927 | 0.928 | 0.865 | 0.970 | 0.970 | 0.950 |
| G  + geometry | 0.933 | 0.934 | 0.878 | 0.972 | 0.971 | 0.952 |
| S  + sun through glass | 0.951 | 0.952 | 0.904 | 0.981 | 0.980 | 0.964 |
| E  + envelope, leakage | 0.963 | 0.963 | 0.945 | 0.986 | 0.986 | 0.974 |
| D  + daylight | 0.963 | 0.963 | 0.944 | 0.985 | 0.986 | 0.974 |
| F  + climate x building | 0.964 | 0.964 | 0.946 | 0.985 | 0.986 | 0.973 |
| F - geometry | 0.964 | 0.964 | 0.946 | 0.985 | 0.985 | 0.972 |
| F - sun | 0.961 | 0.961 | 0.936 | 0.985 | 0.984 | 0.970 |
| F - envelope | 0.963 | 0.963 | 0.942 | 0.985 | 0.985 | 0.973 |
| F - daylight | 0.964 | 0.964 | 0.946 | 0.985 | 0.986 | 0.973 |

## 5. Grouped CV — within-station ranking (median Spearman ρ)

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 0.917 | 0.916 | 0.918 | 0.960 | 0.958 | 0.959 |
| G  + geometry | 0.905 | 0.902 | 0.907 | 0.962 | 0.961 | 0.961 |
| S  + sun through glass | 0.935 | 0.934 | 0.938 | 0.974 | 0.974 | 0.971 |
| E  + envelope, leakage | 0.958 | 0.955 | 0.965 | 0.983 | 0.980 | 0.983 |
| D  + daylight | 0.958 | 0.957 | 0.964 | 0.982 | 0.980 | 0.983 |
| F  + climate x building | 0.959 | 0.958 | 0.965 | 0.982 | 0.981 | 0.981 |
| F - geometry | 0.958 | 0.957 | 0.965 | 0.981 | 0.980 | 0.981 |
| F - sun | 0.960 | 0.957 | 0.959 | 0.981 | 0.979 | 0.979 |
| F - envelope | 0.961 | 0.958 | 0.965 | 0.981 | 0.980 | 0.980 |
| F - daylight | 0.959 | 0.958 | 0.965 | 0.983 | 0.981 | 0.981 |

## 6. Leave one group out — design skill lost when a group is removed from the full set F

| removed group | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak | mean |
|---|---|---|---|---|---|---|---|
| geometry (F-G) | 0.0020 | 0.0002 | -0.0004 | 0.0018 | 0.0028 | 0.0008 | 0.0012 |
| sun through glass (F-S) | 0.0112 | 0.0100 | 0.0181 | 0.0024 | 0.0058 | 0.0057 | 0.0089 |
| envelope and leakage (F-E) | 0.0048 | 0.0045 | 0.0064 | 0.0011 | 0.0022 | -0.0001 | 0.0032 |
| daylight (F-D) | -0.0004 | -0.0019 | -0.0008 | 0.0002 | -0.0008 | -0.0006 | -0.0007 |
| climate x building (D) | 0.0032 | 0.0036 | 0.0036 | -0.0001 | 0.0001 | -0.0022 | 0.0014 |

Positive = skill is lost without that group (it carries information no other group has); near zero or negative = the group adds nothing beyond the others.

## 7a. Unseen station (leave one station out), 9 interpolation stations — MAPE % (lower is better)

REPORTED ONLY, never used to choose (3T1-D4). Interpolation = the 9 stations other than Nuwara Eliya; Nuwara Eliya (the cold edge) is an extrapolation and shown separately.

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 10.3 | 7.1 | 9.0 | 15.1 | 10.7 | 6.4 |
| G  + geometry | 10.4 | 7.4 | 8.7 | 14.9 | 10.6 | 6.4 |
| S  + sun through glass | 9.8 | 6.9 | 8.0 | 14.7 | 10.5 | 6.2 |
| E  + envelope, leakage | 9.6 | 6.6 | 6.9 | 14.7 | 10.7 | 6.0 |
| D  + daylight | 9.4 | 6.6 | 7.1 | 14.6 | 10.7 | 6.0 |
| F  + climate x building | 9.4 | 6.8 | 6.8 | 14.2 | 10.2 | 6.4 |
| F - geometry | 9.7 | 6.9 | 6.6 | 14.4 | 10.2 | 6.6 |
| F - sun | 9.9 | 7.0 | 7.0 | 13.7 | 10.1 | 6.5 |
| F - envelope | 10.2 | 7.1 | 6.9 | 14.7 | 10.5 | 6.2 |
| F - daylight | 9.7 | 7.1 | 6.7 | 14.1 | 10.3 | 6.4 |

## 7b. Interpolation stations — median |station bias| %

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 7.1 | 4.3 | 4.3 | 17.0 | 12.5 | 3.6 |
| G  + geometry | 6.1 | 4.9 | 4.2 | 16.7 | 12.3 | 3.4 |
| S  + sun through glass | 8.1 | 5.5 | 4.3 | 16.8 | 12.3 | 3.4 |
| E  + envelope, leakage | 6.5 | 4.8 | 3.8 | 16.8 | 12.5 | 3.4 |
| D  + daylight | 5.2 | 4.3 | 4.2 | 16.7 | 12.4 | 3.4 |
| F  + climate x building | 7.0 | 5.8 | 3.2 | 15.5 | 11.5 | 2.0 |
| F - geometry | 7.3 | 5.8 | 3.3 | 15.3 | 11.5 | 3.0 |
| F - sun | 8.2 | 5.6 | 3.3 | 14.1 | 11.0 | 3.8 |
| F - envelope | 8.0 | 5.9 | 3.4 | 15.1 | 11.5 | 2.5 |
| F - daylight | 8.0 | 6.5 | 3.2 | 15.5 | 11.4 | 2.1 |

## 7c. Nuwara Eliya left out (extrapolation) — MAPE %

| set | Random forest Cooling | Random forest EUI | Random forest Peak | LightGBM Cooling | LightGBM EUI | LightGBM Peak |
|---|---|---|---|---|---|---|
| R  raw 27 | 77.8 | 37.9 | 33.1 | 54.9 | 26.2 | 21.0 |
| G  + geometry | 80.0 | 37.5 | 32.1 | 55.0 | 26.1 | 20.7 |
| S  + sun through glass | 73.8 | 36.0 | 30.8 | 53.4 | 25.8 | 20.2 |
| E  + envelope, leakage | 78.0 | 38.6 | 28.6 | 53.2 | 25.6 | 20.1 |
| D  + daylight | 75.5 | 37.7 | 29.9 | 53.3 | 25.7 | 20.2 |
| F  + climate x building | 69.5 | 32.5 | 23.1 | 53.1 | 25.6 | 16.8 |
| F - geometry | 66.6 | 31.5 | 22.3 | 53.4 | 26.0 | 17.0 |
| F - sun | 69.3 | 33.8 | 23.0 | 51.8 | 25.0 | 15.9 |
| F - envelope | 69.3 | 33.5 | 21.7 | 55.2 | 26.4 | 16.5 |
| F - daylight | 71.6 | 34.0 | 22.0 | 53.2 | 25.8 | 16.8 |

## 8. Secondary targets (reported only) — grouped-CV design skill

| set | Random forest Lighting | Random forest Core zone | Random forest South zone | Random forest East zone | Random forest North zone | Random forest West zone | LightGBM Lighting | LightGBM Core zone | LightGBM South zone | LightGBM East zone | LightGBM North zone | LightGBM West zone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R  raw 27 | 0.914 | 0.896 | 0.771 | 0.769 | 0.759 | 0.743 | 0.955 | 0.970 | 0.928 | 0.916 | 0.926 | 0.913 |
| F - daylight | 0.947 | 0.941 | 0.812 | 0.806 | 0.807 | 0.801 | 0.972 | 0.978 | 0.930 | 0.928 | 0.926 | 0.919 |

## Reference

Untuned 2T.7 random forest on the 27 raw inputs (S0 reference): Cooling 0.740, EUI 0.736, Peak 0.759. Set R with the random forest reproduces it.

## Settings

- Random forest: `{"n_estimators": 300, "min_samples_leaf": 2, "max_features": 0.3333333333333333, "n_jobs": -1, "random_state": 42}`
- LightGBM: `{"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "max_depth": -1, "min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 1.0, "reg_alpha": 0.0, "reg_lambda": 0.0, "random_state": 42, "n_jobs": -1, "deterministic": true, "force_col_wise": true, "verbose": -1}`
- Environment: Python 3.13.9, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, matplotlib 3.11.2
