# Hyper-parameter tuning (3T.3, runs B, D, E)

Updated 2026-12-16T07:54:36 UTC. Optuna TPE (seed 42, 10 random start-up trials), no pruning, budgets {'rf': 60, 'xgb': 60, 'lgbm': 60, 'mlp': 30, 'gpr': 0}. Objective: grouped-CV RMSE over all rows (MLP: mean RMSE/SD over the 3 primary targets). Search spaces: config.yaml `benchmark_3t3.search_spaces`.

| study | trials | best objective | best trial | design skill at best | trials to reach best + 1 % | parameters at a range edge |
|---|---|---|---|---|---|---|
| lgbm__cooling_total_kwh_m2 | 60 | 3.7338 | 44 | Cooling 0.973 | 37 | — |
| lgbm__cooling_total_kwh_m2__R | 60 | 5.0098 | 47 | Cooling 0.951 | 46 | — |
| lgbm__eui_kwh_m2 | 60 | 3.7543 | 53 | EUI 0.971 | 54 | n_estimators at high end (2821) |
| lgbm__eui_kwh_m2__R | 60 | 5.1489 | 51 | EUI 0.946 | 52 | — |
| lgbm__lighting_kwh_m2 | 60 | 0.1372 | 58 | Lighting 0.987 | 59 | — |
| lgbm__peak_cooling_w_m2 | 60 | 2.6490 | 48 | Peak cooling 0.973 | 32 | — |
| lgbm__peak_cooling_w_m2__R | 60 | 4.1625 | 54 | Peak cooling 0.933 | 38 | — |
| lgbm__zone_cooling_core_kwh_m2 | 60 | 2.0937 | 57 | Zone core 0.987 | 58 | — |
| lgbm__zone_cooling_east_kwh_m2 | 60 | 8.3458 | 54 | Zone east 0.967 | 45 | — |
| lgbm__zone_cooling_north_kwh_m2 | 60 | 7.9723 | 56 | Zone north 0.967 | 38 | — |
| lgbm__zone_cooling_south_kwh_m2 | 60 | 6.7879 | 45 | Zone south 0.968 | 46 | — |
| lgbm__zone_cooling_west_kwh_m2 | 60 | 8.1948 | 59 | Zone west 0.964 | 60 | n_estimators at high end (2867) |
| mlp__all | 30 | 0.0572 | 20 | Cooling 0.994, EUI 0.993, Peak cooling 0.986 | 21 | n_layers at low end (2) |
| mlp__all__R | 30 | 0.0682 | 18 | Cooling 0.990, EUI 0.989, Peak cooling 0.983 | 19 | n_layers at low end (2); dropout at low end (0.005495443680048815) |
| rf__cooling_total_kwh_m2 | 60 | 7.7131 | 55 | Cooling 0.883 | 12 | min_samples_leaf at low end (1) |
| rf__cooling_total_kwh_m2__R | 60 | 10.7366 | 22 | Cooling 0.774 | 13 | — |
| rf__eui_kwh_m2 | 60 | 7.6788 | 30 | EUI 0.879 | 12 | min_samples_leaf at low end (1) |
| rf__eui_kwh_m2__R | 60 | 10.5222 | 32 | EUI 0.773 | 2 | min_samples_leaf at low end (1) |
| rf__peak_cooling_w_m2 | 60 | 4.8454 | 42 | Peak cooling 0.909 | 25 | min_samples_leaf at low end (1); max_samples at high end (0.9912369217766528) |
| rf__peak_cooling_w_m2__R | 60 | 7.1204 | 25 | Peak cooling 0.804 | 12 | min_samples_leaf at low end (1) |
| xgb__cooling_total_kwh_m2 | 60 | 3.6935 | 52 | Cooling 0.973 | 53 | n_estimators at high end (2878); max_depth at low end (2) |
| xgb__cooling_total_kwh_m2__R | 60 | 5.8023 | 53 | Cooling 0.934 | 43 | — |
| xgb__eui_kwh_m2 | 60 | 3.7666 | 57 | EUI 0.971 | 52 | n_estimators at high end (2922) |
| xgb__eui_kwh_m2__R | 60 | 5.9238 | 45 | EUI 0.928 | 46 | — |
| xgb__peak_cooling_w_m2 | 60 | 2.7013 | 51 | Peak cooling 0.972 | 44 | n_estimators at high end (2872) |
| xgb__peak_cooling_w_m2__R | 60 | 3.7213 | 50 | Peak cooling 0.946 | 51 | subsample at low end (0.5039499038527759) |

A parameter at a range edge means the best value may lie outside the searched range; it is reported (sensitivity note), not acted on — the ranges are frozen.

## Parameter importance (fANOVA share of objective variance)

- **lgbm__cooling_total_kwh_m2**: n_estimators 0.50, learning_rate 0.36, min_child_samples 0.11, subsample 0.02, colsample_bytree 0.02
- **lgbm__cooling_total_kwh_m2__R**: reg_alpha 0.45, learning_rate 0.23, n_estimators 0.21, colsample_bytree 0.06, min_child_samples 0.02
- **lgbm__eui_kwh_m2**: reg_alpha 0.66, n_estimators 0.15, min_child_samples 0.08, num_leaves 0.06, subsample 0.03
- **lgbm__eui_kwh_m2__R**: reg_alpha 0.29, n_estimators 0.25, num_leaves 0.18, learning_rate 0.14, min_child_samples 0.07
- **lgbm__lighting_kwh_m2**: learning_rate 0.37, n_estimators 0.28, reg_alpha 0.15, subsample 0.11, min_child_samples 0.07
- **lgbm__peak_cooling_w_m2**: n_estimators 0.54, learning_rate 0.27, min_child_samples 0.15, colsample_bytree 0.02, subsample 0.02
- **lgbm__peak_cooling_w_m2__R**: reg_alpha 0.38, n_estimators 0.19, colsample_bytree 0.13, min_child_samples 0.10, num_leaves 0.10
- **lgbm__zone_cooling_core_kwh_m2**: n_estimators 0.36, learning_rate 0.29, min_child_samples 0.16, num_leaves 0.11, colsample_bytree 0.04
- **lgbm__zone_cooling_east_kwh_m2**: n_estimators 0.63, learning_rate 0.29, min_child_samples 0.06, num_leaves 0.01, subsample 0.00
- **lgbm__zone_cooling_north_kwh_m2**: n_estimators 0.85, min_child_samples 0.04, learning_rate 0.04, colsample_bytree 0.04, num_leaves 0.02
- **lgbm__zone_cooling_south_kwh_m2**: n_estimators 0.55, learning_rate 0.31, min_child_samples 0.07, colsample_bytree 0.02, subsample 0.02
- **lgbm__zone_cooling_west_kwh_m2**: n_estimators 0.63, learning_rate 0.29, colsample_bytree 0.03, min_child_samples 0.03, num_leaves 0.02
- **mlp__all**: width 0.41, dropout 0.30, lr 0.18, n_layers 0.08, batch_size 0.03
- **mlp__all__R**: dropout 0.88, lr 0.05, batch_size 0.03, n_layers 0.02, width 0.01
- **rf__cooling_total_kwh_m2**: max_features 0.69, min_samples_leaf 0.23, max_samples 0.05, max_depth 0.02
- **rf__cooling_total_kwh_m2__R**: max_features 0.84, min_samples_leaf 0.12, max_samples 0.03, max_depth 0.01
- **rf__eui_kwh_m2**: max_features 0.74, min_samples_leaf 0.18, max_depth 0.04, max_samples 0.03
- **rf__eui_kwh_m2__R**: max_features 0.83, min_samples_leaf 0.13, max_samples 0.03, max_depth 0.01
- **rf__peak_cooling_w_m2**: max_features 0.65, min_samples_leaf 0.28, max_samples 0.04, max_depth 0.03
- **rf__peak_cooling_w_m2__R**: max_features 0.77, min_samples_leaf 0.17, max_samples 0.06, max_depth 0.00
- **xgb__cooling_total_kwh_m2**: n_estimators 0.43, learning_rate 0.34, max_depth 0.13, subsample 0.05, min_child_weight 0.03
- **xgb__cooling_total_kwh_m2__R**: n_estimators 0.68, reg_alpha 0.19, subsample 0.05, learning_rate 0.04, min_child_weight 0.03
- **xgb__eui_kwh_m2**: reg_alpha 0.64, n_estimators 0.14, max_depth 0.08, learning_rate 0.08, subsample 0.05
- **xgb__eui_kwh_m2__R**: n_estimators 0.62, max_depth 0.13, learning_rate 0.09, reg_alpha 0.07, min_child_weight 0.05
- **xgb__peak_cooling_w_m2**: reg_alpha 0.52, n_estimators 0.25, learning_rate 0.11, min_child_weight 0.05, max_depth 0.05
- **xgb__peak_cooling_w_m2__R**: n_estimators 0.85, max_depth 0.05, reg_alpha 0.05, subsample 0.04, min_child_weight 0.00
