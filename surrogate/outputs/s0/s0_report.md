# S0 reproduction check (Study 2, step 3T.1)

**PASS** - the untuned random forest of the dataset gate (2T.7) re-run through the surrogate harness; design skill must match 2T.7 within ± 0.002 for all 9 targets.

Run 2026-12-14T13:58:35 UTC, 19 s, dataset sha256 `b957100c7494…` (schema 3), 27 inputs, scikit-learn 1.9.1.

| Target | Role | Design skill, 2T.7 | Design skill, now | Difference | Result | Pooled R² | Lowest within-station R² (station) | Cooler stations: design skill | Cooler stations: lowest within-station R² (station) | Spearman (median) | Top-10 % hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | primary | 0.740426 | 0.740426 | +0.000000 | PASS | 0.927 | 0.609 (diyatalawa) | 0.627 | 0.609 (diyatalawa) | 0.917 | 0.720 |
| eui_kwh_m2 | primary | 0.736341 | 0.736341 | -0.000000 | PASS | 0.928 | 0.603 (nuwara_eliya) | 0.620 | 0.603 (nuwara_eliya) | 0.916 | 0.725 |
| peak_cooling_w_m2 | primary | 0.759096 | 0.759096 | +0.000000 | PASS | 0.865 | 0.618 (nuwara_eliya) | 0.685 | 0.618 (nuwara_eliya) | 0.918 | 0.720 |
| lighting_kwh_m2 | secondary | 0.914242 | 0.914242 | -0.000000 | PASS | 0.914 | 0.908 (colombo) | 0.913 | 0.908 (diyatalawa) | 0.959 | 0.878 |
| zone_cooling_core_kwh_m2 | secondary | 0.895625 | 0.895625 | +0.000000 | PASS | 0.967 | 0.795 (diyatalawa) | 0.819 | 0.795 (diyatalawa) | 0.960 | 0.792 |
| zone_cooling_south_kwh_m2 | secondary | 0.770995 | 0.770995 | -0.000000 | PASS | 0.915 | 0.662 (nuwara_eliya) | 0.713 | 0.662 (nuwara_eliya) | 0.919 | 0.647 |
| zone_cooling_east_kwh_m2 | secondary | 0.769028 | 0.769028 | +0.000000 | PASS | 0.900 | 0.682 (nuwara_eliya) | 0.723 | 0.682 (nuwara_eliya) | 0.913 | 0.645 |
| zone_cooling_north_kwh_m2 | secondary | 0.758833 | 0.758833 | -0.000000 | PASS | 0.891 | 0.658 (nuwara_eliya) | 0.710 | 0.658 (nuwara_eliya) | 0.901 | 0.642 |
| zone_cooling_west_kwh_m2 | secondary | 0.742620 | 0.742620 | -0.000000 | PASS | 0.892 | 0.645 (nuwara_eliya) | 0.690 | 0.645 (nuwara_eliya) | 0.904 | 0.675 |

Cooler stations (EEBC zones mixed + upland, decision 3T1-D3): diyatalawa, kandy, nuwara_eliya, ratnapura. Their columns, Spearman and the top-10 % hit rate are recorded here as the untuned baseline for gate check S1c and later steps; S0 itself checks design skill only.
