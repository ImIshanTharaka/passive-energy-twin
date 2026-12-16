# Model benchmark (3T.3)

Built 2026-12-16T10:21:04 UTC, dataset sha256 `b957100c7494…`, config MD5 `b2f80405…`. Grouped CV = the 2T.7 folds (seed 42); design skill = share of the differences between designs within a station that the model explains. Primary targets on F-D, secondary on F (3T3-D1). Training split only.

## 1. RQ1 grid — grouped-CV design skill (higher is better)

| model | Cooling R untuned | Cooling F-D untuned | Cooling tuned | EUI R untuned | EUI F-D untuned | EUI tuned | Peak cooling R untuned | Peak cooling F-D untuned | Peak cooling tuned |
|---|---|---|---|---|---|---|---|---|---|
| Random forest | 0.740 | 0.873 | 0.883 | 0.736 | 0.870 | 0.879 | 0.759 | 0.904 | 0.909 |
| XGBoost | 0.858 | 0.924 | 0.973 | 0.855 | 0.925 | 0.971 | 0.874 | 0.931 | 0.972 |
| LightGBM | 0.894 | 0.947 | 0.973 | 0.890 | 0.948 | 0.971 | 0.910 | 0.952 | 0.973 |
| Gaussian process | 0.941 | 0.959 | 0.959 | 0.938 | 0.961 | 0.961 | 0.960 | 0.964 | 0.964 |
| Neural network (MLP) | 0.987 | 0.993 | 0.994 | 0.987 | 0.992 | 0.993 | 0.979 | 0.984 | 0.986 |

The GPR is not tuned by Optuna (3T3-D4): its 'tuned' column is the maximum-likelihood fit.

## 2. Tuned — cooler stations: lowest within-station R² (gate S1c mark 0.80)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.771 | 0.755 | 0.826 |
| XGBoost | 0.945 | 0.934 | 0.942 |
| LightGBM | 0.939 | 0.930 | 0.940 |
| Gaussian process | 0.860 | 0.899 | 0.916 |
| Neural network (MLP) | 0.975 | 0.974 | 0.969 |
Cooler stations = EEBC mixed + upland zones: diyatalawa, kandy, nuwara_eliya, ratnapura.

## 3. Tuned — cooler stations: design skill

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.802 | 0.793 | 0.857 |
| XGBoost | 0.958 | 0.948 | 0.954 |
| LightGBM | 0.954 | 0.947 | 0.957 |
| Gaussian process | 0.929 | 0.940 | 0.943 |
| Neural network (MLP) | 0.989 | 0.988 | 0.981 |

## 4. Tuned — pooled R² (reported, no mark)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.967 | 0.967 | 0.949 |
| XGBoost | 0.992 | 0.992 | 0.984 |
| LightGBM | 0.992 | 0.992 | 0.985 |
| Gaussian process | 0.988 | 0.989 | 0.980 |
| Neural network (MLP) | 0.998 | 0.998 | 0.992 |

## 5. Tuned — MAE (kWh/m² or W/m²)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 5.53 | 5.51 | 3.45 |
| XGBoost | 2.73 | 2.68 | 1.85 |
| LightGBM | 2.63 | 2.64 | 1.86 |
| Gaussian process | 3.29 | 3.11 | 2.02 |
| Neural network (MLP) | 1.29 | 1.30 | 1.36 |

## 6. Tuned — RMSE

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 7.71 | 7.68 | 4.85 |
| XGBoost | 3.69 | 3.77 | 2.70 |
| LightGBM | 3.73 | 3.75 | 2.65 |
| Gaussian process | 4.57 | 4.37 | 3.04 |
| Neural network (MLP) | 1.78 | 1.79 | 1.88 |

## 7. Tuned — CV(RMSE)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.062 | 0.046 | 0.068 |
| XGBoost | 0.030 | 0.022 | 0.038 |
| LightGBM | 0.030 | 0.022 | 0.037 |
| Gaussian process | 0.037 | 0.026 | 0.043 |
| Neural network (MLP) | 0.014 | 0.011 | 0.026 |

## 8. Tuned — within-station ranking (median Spearman ρ)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.961 | 0.960 | 0.967 |
| XGBoost | 0.988 | 0.989 | 0.989 |
| LightGBM | 0.990 | 0.990 | 0.988 |
| Gaussian process | 0.980 | 0.981 | 0.981 |
| Neural network (MLP) | 0.997 | 0.997 | 0.993 |

## 9. Tuned — top-10 % hit rate

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.772 | 0.775 | 0.780 |
| XGBoost | 0.860 | 0.855 | 0.857 |
| LightGBM | 0.872 | 0.875 | 0.857 |
| Gaussian process | 0.863 | 0.882 | 0.845 |
| Neural network (MLP) | 0.945 | 0.927 | 0.897 |

## 10. Fresh-fold check — design skill on GroupKFold seed 7

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.883 | 0.879 | 0.909 |
| XGBoost | 0.972 | 0.970 | 0.970 |
| LightGBM | 0.974 | 0.971 | 0.972 |
| Gaussian process | 0.956 | 0.958 | 0.960 |
| Neural network (MLP) | 0.994 | 0.993 | 0.987 |

## 10b. Tuning optimism = skill(seed 42) − skill(seed 7)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.0003 | -0.0001 | 0.0003 |
| XGBoost | 0.0014 | 0.0004 | 0.0013 |
| LightGBM | -0.0010 | 0.0006 | 0.0012 |
| Gaussian process | 0.0029 | 0.0028 | 0.0038 |
| Neural network (MLP) | 0.0001 | 0.0001 | -0.0003 |
Positive = the seed-42 number is flattered by tuning on those folds; a few thousandths is normal.

## 11. Unseen station (LOCO, 9 interpolation stations) — MAPE % (used by M10 for primary targets)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 11.3 | 8.1 | 6.8 |
| XGBoost | 10.0 | 6.9 | 4.8 |
| LightGBM | 8.9 | 5.9 | 5.5 |
| Gaussian process | 3.2 | 2.2 | 8.4 |
| Neural network (MLP) | 3.0 | 2.1 | 8.0 |

## 11b. LOCO median |station bias| % (M7 limit 10 % for cooling and EUI, judged in 3T.4)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 8.2 | 6.9 | 3.0 |
| XGBoost | 9.4 | 5.8 | 4.0 |
| LightGBM | 5.2 | 4.8 | 3.7 |
| Gaussian process | 0.7 | 1.3 | 7.2 |
| Neural network (MLP) | 1.5 | 1.2 | 6.5 |

## 11c. LOCO bias-removed R² (ranking at an unseen station)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 0.856 | 0.853 | 0.927 |
| XGBoost | 0.957 | 0.944 | 0.961 |
| LightGBM | 0.949 | 0.953 | 0.968 |
| Gaussian process | 0.963 | 0.968 | 0.957 |
| Neural network (MLP) | 0.990 | 0.990 | 0.974 |

## 11d. Extrapolation: nuwara_eliya left out — MAPE % (reported only, 3T1-D4)

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 67.0 | 33.2 | 20.2 |
| XGBoost | 56.7 | 29.8 | 19.4 |
| LightGBM | 65.4 | 29.4 | 17.8 |
| Gaussian process | 16.9 | 9.8 | 23.9 |
| Neural network (MLP) | 32.1 | 15.7 | 22.4 |

## 12. Training time — mean fit seconds per fold

| model | Cooling | EUI | Peak cooling |
|---|---|---|---|
| Random forest | 3.1 | 2.7 | 2.8 |
| XGBoost | 1.6 | 2.2 | 3.0 |
| LightGBM | 2.4 | 3.6 | 2.0 |
| Gaussian process | 150.0 | 112.9 | 106.6 |
| Neural network (MLP) | 27.5 | 27.5 | 27.5 |
MLP: one fit trains all 9 targets, so its time is the whole network's.

## 13. Transfer check — mean untuned skill over the 3 primary targets

| model | F-D | R | triggered |
|---|---|---|---|
| XGBoost | 0.9269 | 0.8625 | no |
| Gaussian process | 0.9613 | 0.9463 | no |
| Neural network (MLP) | 0.9896 | 0.9844 | no |

## 14. Secondary targets on F — design skill (LightGBM + best other family)

| model | Lighting | Zone core | Zone south | Zone east | Zone north | Zone west |
|---|---|---|---|---|---|---|
| LightGBM | 0.987 | 0.987 | 0.968 | 0.967 | 0.967 | 0.964 |
| Neural network (MLP) | 0.985 | 0.992 | 0.991 | 0.992 | 0.992 | 0.990 |

## 15. Selection (M10, pre-registered) and CV-stage gate

| target | selected | inputs | status | rule | gate (CV stage) |
|---|---|---|---|---|---|
| Cooling | Neural network (MLP) | F-D | provisional_until_3T.4 | lowest LOCO MAPE, 9 interpolation stations (ties within 0.5 points -> LightGBM) | S1 PASS (design_skill 0.994, pooled_r2 0.998); S1c PASS (within_r2_min 0.975) |
| EUI | Neural network (MLP) | F-D | provisional_until_3T.4 | lowest LOCO MAPE, 9 interpolation stations (ties within 0.5 points -> LightGBM) | S1 PASS (design_skill 0.993, pooled_r2 0.998); S1c PASS (within_r2_min 0.974) |
| Peak cooling | XGBoost | F-D | provisional_until_3T.4 | lowest LOCO MAPE, 9 interpolation stations (ties within 0.5 points -> LightGBM) | S1 PASS (design_skill 0.972, pooled_r2 0.984); S1c PASS (within_r2_min 0.942) |
| Lighting | LightGBM | F | final | highest grouped skill (ties within 0.005 -> LightGBM) | S2 PASS (design_skill 0.987) |
| Zone core | Neural network (MLP) | F | final | highest grouped skill (ties within 0.005 -> LightGBM) | S2 PASS (design_skill 0.992) |
| Zone south | Neural network (MLP) | F | final | highest grouped skill (ties within 0.005 -> LightGBM) | S2 PASS (design_skill 0.991) |
| Zone east | Neural network (MLP) | F | final | highest grouped skill (ties within 0.005 -> LightGBM) | S2 PASS (design_skill 0.992) |
| Zone north | Neural network (MLP) | F | final | highest grouped skill (ties within 0.005 -> LightGBM) | S2 PASS (design_skill 0.992) |
| Zone west | Neural network (MLP) | F | final | highest grouped skill (ties within 0.005 -> LightGBM) | S2 PASS (design_skill 0.990) |

**M7 preview** (decided in 3T.4 on the final picks): median |station bias| Cooling 1.5 %, EUI 1.2 % vs limit 10.0 % → within the limit.

Primary picks are provisional until 3T.4 adds target forms and judges M7. The binding gate (S1–S8) is evaluated in 3T.7 on the holdout.
