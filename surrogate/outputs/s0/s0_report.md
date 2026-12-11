# S0 reproduction check (Study 2, step 3T.1)

**PASS** - the untuned random forest of the dataset gate (2T.7) re-run through the surrogate harness; design skill must match 2T.7 within ± 0.002 for all 9 targets.

Run 2026-12-11T14:18:54 UTC, 15 s, dataset sha256 `806943b122be…`, 35 inputs, scikit-learn 1.9.1.

| Target | Role | Design skill, 2T.7 | Design skill, now | Difference | Result | Pooled R² | Lowest within-station R² (station) | Cooler stations: design skill | Cooler stations: lowest within-station R² (station) | Spearman (median) | Top-10 % hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | primary | 0.735643 | 0.735643 | -0.000000 | PASS | 0.926 | 0.601 (diyatalawa) | 0.611 | 0.601 (diyatalawa) | 0.920 | 0.708 |
| eui_kwh_m2 | primary | 0.734420 | 0.734420 | +0.000000 | PASS | 0.928 | 0.594 (diyatalawa) | 0.609 | 0.594 (diyatalawa) | 0.918 | 0.715 |
| peak_cooling_w_m2 | primary | 0.758886 | 0.758886 | -0.000000 | PASS | 0.865 | 0.584 (nuwara_eliya) | 0.672 | 0.584 (nuwara_eliya) | 0.918 | 0.735 |
| lighting_kwh_m2 | secondary | 0.908920 | 0.908920 | -0.000000 | PASS | 0.909 | 0.900 (diyatalawa) | 0.908 | 0.900 (diyatalawa) | 0.958 | 0.878 |
| zone_cooling_core_kwh_m2 | secondary | 0.888011 | 0.888011 | -0.000000 | PASS | 0.965 | 0.784 (diyatalawa) | 0.796 | 0.784 (diyatalawa) | 0.955 | 0.790 |
| zone_cooling_south_kwh_m2 | secondary | 0.767209 | 0.767209 | -0.000000 | PASS | 0.914 | 0.648 (nuwara_eliya) | 0.700 | 0.648 (nuwara_eliya) | 0.920 | 0.657 |
| zone_cooling_east_kwh_m2 | secondary | 0.765186 | 0.765186 | +0.000000 | PASS | 0.898 | 0.678 (nuwara_eliya) | 0.708 | 0.678 (nuwara_eliya) | 0.914 | 0.640 |
| zone_cooling_north_kwh_m2 | secondary | 0.750634 | 0.750634 | +0.000000 | PASS | 0.888 | 0.636 (nuwara_eliya) | 0.690 | 0.636 (nuwara_eliya) | 0.899 | 0.625 |
| zone_cooling_west_kwh_m2 | secondary | 0.736436 | 0.736436 | -0.000000 | PASS | 0.889 | 0.619 (nuwara_eliya) | 0.674 | 0.619 (nuwara_eliya) | 0.904 | 0.662 |

Cooler stations (EEBC zones mixed + upland, decision 3T1-D3): diyatalawa, kandy, nuwara_eliya, ratnapura. Their columns, Spearman and the top-10 % hit rate are recorded here as the untuned baseline for gate check S1c and later steps; S0 itself checks design skill only.
