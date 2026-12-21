# 3T.6 - final models, physics checks and explanations

Plan: `claude/Phase3T.6_Execution_Plan.md` (decisions 3T6-D1...D7). Config block `explain_3t6`.

## Final models (3T6-D1)

Fitted once on 4000 training runs; files in `surrogate/outputs/models` (reload identical: True).

Pipeline check (grouped fold 0 refitted with the final-fit code vs the saved test predictions):

| Target | Saved file | Max relative difference | OK |
|---|---|---|---|
| cooling_total_kwh_m2 | benchmark | 6.5e-15 | yes |
| eui_kwh_m2 | benchmark | 7.7e-15 | yes |
| peak_cooling_w_m2 | benchmark | 1.8e-16 | yes |
| lighting_kwh_m2 | r1 | 1.7e-15 | yes |

| Model | SHA-256 (first 12) | Fit s |
|---|---|---|
| network | f1ad8ad7d499 | 18.96 |
| peak | 4fde6853fdf9 | 2.69 |

| Target | In-sample RMSE |
|---|---|
| cooling_total_kwh_m2 | 0.913 |
| eui_kwh_m2 | 0.904 |
| peak_cooling_w_m2 | 0.496 |
| lighting_kwh_m2 | 0.063 |

## Edge test against EnergyPlus one-at-a-time runs (gate S5)

**S5 PASS** - 45 informative (input, bound) pairs (1 duplicate of base dropped) x 2 stations x 4 targets; 160 counted changes (EnergyPlus change > 2% of base); same direction 100.0% (needs >= 90%); main levers 64/64; R2 of model change vs EnergyPlus change 0.987; median model/EnergyPlus change ratio 1.03.

| Target | Correct / counted |
|---|---|
| cooling_total_kwh_m2 | 53 / 53 |
| eui_kwh_m2 | 45 / 45 |
| lighting_kwh_m2 | 12 / 12 |
| peak_cooling_w_m2 | 50 / 50 |

Main-lever misses: 0

Other misses: 0

No model response to a counted change: 0

## Sweeps (gate S6)

**S6 OK** (WARN if more than 1% of designs at the judged stations move against physics by more than the model's grouped-CV RMSE). Window ratio is judged at the 6 warm stations only (3T6-D3).

| Input | Target | Expected | Judged at | Designs | Share reversing | Largest reversal | CV RMSE |
|---|---|---|---|---|---|---|---|
| glazing_shgc | cooling_total_kwh_m2 | up | all | 2000 | 0.00% | 0.000 | 1.778 |
| glazing_shgc | eui_kwh_m2 | up | all | 2000 | 0.00% | 0.545 | 1.794 |
| glazing_shgc | peak_cooling_w_m2 | up | all | 2000 | 0.00% | 1.305 | 2.701 |
| roof_solar_absorptance | cooling_total_kwh_m2 | up | all | 2000 | 0.00% | 0.000 | 1.778 |
| roof_solar_absorptance | eui_kwh_m2 | up | all | 2000 | 0.00% | 0.000 | 1.794 |
| wall_solar_absorptance | cooling_total_kwh_m2 | up | all | 2000 | 0.00% | 0.421 | 1.778 |
| wall_solar_absorptance | eui_kwh_m2 | up | all | 2000 | 0.00% | 0.622 | 1.794 |
| vt_shgc_ratio | lighting_kwh_m2 | down | all | 2000 | 0.00% | 0.142 | 0.158 |
| wwr_north | cooling_total_kwh_m2 | up | warm | 1200 | 0.17% | 5.256 | 1.778 |
| wwr_east | cooling_total_kwh_m2 | up | warm | 1200 | 0.25% | 2.003 | 1.778 |
| wwr_south | cooling_total_kwh_m2 | up | warm | 1200 | 0.33% | 4.617 | 1.778 |
| wwr_west | cooling_total_kwh_m2 | up | warm | 1200 | 0.50% | 3.191 | 1.778 |

Reported only (cool stations, window ratio):

| Input | Station | Share reversing | Share with net decrease |
|---|---|---|---|
| wwr_north | diyatalawa | 0.0% | 4.5% |
| wwr_north | kandy | 0.0% | 1.5% |
| wwr_north | nuwara_eliya | 2.5% | 5.0% |
| wwr_north | ratnapura | 0.5% | 3.5% |
| wwr_east | diyatalawa | 0.0% | 6.0% |
| wwr_east | kandy | 0.0% | 4.0% |
| wwr_east | nuwara_eliya | 2.0% | 10.5% |
| wwr_east | ratnapura | 0.0% | 5.5% |
| wwr_south | diyatalawa | 1.5% | 4.5% |
| wwr_south | kandy | 1.0% | 2.0% |
| wwr_south | nuwara_eliya | 1.5% | 5.0% |
| wwr_south | ratnapura | 0.0% | 1.5% |
| wwr_west | diyatalawa | 0.5% | 3.0% |
| wwr_west | kandy | 1.0% | 2.0% |
| wwr_west | nuwara_eliya | 0.5% | 5.0% |
| wwr_west | ratnapura | 0.0% | 3.0% |

## SHAP in user inputs (3T6-D4)

Share of mean |SHAP| per group, final models vs the 2T.7 random forest (climate = the whole station as one block):

| Target | Group | Final | 2T.7 | Difference |
|---|---|---|---|---|
| cooling_total_kwh_m2 | climate | 49.9% | 55.9% | -6.0% |
| cooling_total_kwh_m2 | geometry | 12.9% | 13.1% | -0.2% |
| cooling_total_kwh_m2 | opaque_envelope | 13.5% | 14.9% | -1.5% |
| cooling_total_kwh_m2 | glazing | 12.3% | 11.7% | +0.6% |
| cooling_total_kwh_m2 | window_area | 6.2% | 2.9% | +3.3% |
| cooling_total_kwh_m2 | shading | 2.3% | 1.1% | +1.2% |
| cooling_total_kwh_m2 | orientation | 2.9% | 0.4% | +2.6% |
| eui_kwh_m2 | climate | 50.6% | 56.6% | -6.0% |
| eui_kwh_m2 | geometry | 12.2% | 12.2% | -0.0% |
| eui_kwh_m2 | opaque_envelope | 13.7% | 15.2% | -1.5% |
| eui_kwh_m2 | glazing | 12.2% | 11.8% | +0.4% |
| eui_kwh_m2 | window_area | 6.1% | 2.8% | +3.3% |
| eui_kwh_m2 | shading | 2.3% | 1.1% | +1.2% |
| eui_kwh_m2 | orientation | 3.0% | 0.4% | +2.6% |
| lighting_kwh_m2 | climate | 1.8% | 0.7% | +1.1% |
| lighting_kwh_m2 | geometry | 61.2% | 66.7% | -5.5% |
| lighting_kwh_m2 | opaque_envelope | 1.4% | 1.4% | -0.0% |
| lighting_kwh_m2 | glazing | 22.6% | 24.8% | -2.2% |
| lighting_kwh_m2 | window_area | 7.8% | 4.3% | +3.5% |
| lighting_kwh_m2 | shading | 4.4% | 1.8% | +2.6% |
| lighting_kwh_m2 | orientation | 0.8% | 0.3% | +0.5% |
| peak_cooling_w_m2 | climate | 36.7% | 41.8% | -5.1% |
| peak_cooling_w_m2 | geometry | 19.6% | 21.4% | -1.8% |
| peak_cooling_w_m2 | opaque_envelope | 19.0% | 20.7% | -1.7% |
| peak_cooling_w_m2 | glazing | 11.9% | 11.1% | +0.9% |
| peak_cooling_w_m2 | window_area | 6.4% | 3.0% | +3.3% |
| peak_cooling_w_m2 | shading | 2.2% | 1.5% | +0.7% |
| peak_cooling_w_m2 | orientation | 4.1% | 0.5% | +3.6% |

Ranking of the 23 design inputs vs 2T.7:

| Target | Spearman | Top-5 overlap | Same top input | Top 5 (final) | Top 5 (2T.7) |
|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 0.95 | 5 | yes | roof_solar_absorptance, glazing_shgc, floor_area, n_floors, floor_height | roof_solar_absorptance, glazing_shgc, floor_area, n_floors, floor_height |
| eui_kwh_m2 | 0.94 | 4 | yes | roof_solar_absorptance, glazing_shgc, floor_area, n_floors, floor_height | roof_solar_absorptance, glazing_shgc, floor_area, n_floors, roof_u_value |
| lighting_kwh_m2 | 0.83 | 5 | yes | floor_area, glazing_shgc, aspect_ratio, vt_shgc_ratio, floor_height | floor_area, aspect_ratio, vt_shgc_ratio, glazing_shgc, floor_height |
| peak_cooling_w_m2 | 0.96 | 5 | yes | roof_solar_absorptance, n_floors, glazing_shgc, floor_area, roof_u_value | roof_solar_absorptance, n_floors, roof_u_value, glazing_shgc, floor_area |

Largest per-station design-group share difference vs 2T.7: 10.4%. Settings: {'rows_per_station': 100, 'background': 100, 'max_evals': 500}.

## Largest-error runs of 2T.7, re-checked (3T6-D6)

27 runs (60 run-target rows); median error 89% lower than the 2T.7 random forest; still wrong by more than 3x the model RMSE: 23.

| Target | Rows | Median error 2T.7 | Median error final | Largest final | Model RMSE | Still wrong |
|---|---|---|---|---|---|---|
| cooling_total_kwh_m2 | 20 | 50.74 | 4.33 | 8.53 | 1.78 | 6 |
| eui_kwh_m2 | 20 | 49.25 | 4.25 | 8.14 | 1.79 | 5 |
| peak_cooling_w_m2 | 20 | 36.20 | 9.97 | 37.83 | 2.70 | 12 |
- main_B1671_jaffna / cooling_total_kwh_m2: EnergyPlus 270.5, model 261.9 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1714_jaffna / cooling_total_kwh_m2: EnergyPlus 231.9, model 225.4 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1512_jaffna / cooling_total_kwh_m2: EnergyPlus 233.0, model 226.1 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0185_batticaloa / cooling_total_kwh_m2: EnergyPlus 244.1, model 236.1 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0275_batticaloa / cooling_total_kwh_m2: EnergyPlus 252.9, model 246.1 (cooling set-point not met in EnergyPlus (unmet hours))
- main_A058_ratnapura / cooling_total_kwh_m2: EnergyPlus 170.8, model 176.2 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1671_jaffna / eui_kwh_m2: EnergyPlus 310.0, model 301.9 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1714_jaffna / eui_kwh_m2: EnergyPlus 271.1, model 264.8 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1512_jaffna / eui_kwh_m2: EnergyPlus 273.3, model 266.5 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0185_batticaloa / eui_kwh_m2: EnergyPlus 284.7, model 276.6 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0275_batticaloa / eui_kwh_m2: EnergyPlus 295.8, model 289.4 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1671_jaffna / peak_cooling_w_m2: EnergyPlus 163.8, model 126.0 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B2093_kandy / peak_cooling_w_m2: EnergyPlus 157.3, model 127.7 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0851_diyatalawa / peak_cooling_w_m2: EnergyPlus 112.0, model 101.5 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0942_galle / peak_cooling_w_m2: EnergyPlus 156.6, model 145.6 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B2011_kandy / peak_cooling_w_m2: EnergyPlus 125.6, model 107.3 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B2219_nuwara_eliya / peak_cooling_w_m2: EnergyPlus 96.7, model 85.9 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1702_jaffna / peak_cooling_w_m2: EnergyPlus 159.0, model 149.2 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0743_diyatalawa / peak_cooling_w_m2: EnergyPlus 99.9, model 85.9 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0670_diyatalawa / peak_cooling_w_m2: EnergyPlus 109.6, model 99.4 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0284_batticaloa / peak_cooling_w_m2: EnergyPlus 124.7, model 116.5 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B0149_batticaloa / peak_cooling_w_m2: EnergyPlus 163.9, model 151.0 (cooling set-point not met in EnergyPlus (unmet hours))
- main_B1968_kandy / peak_cooling_w_m2: EnergyPlus 118.5, model 103.3 (cooling set-point not met in EnergyPlus (unmet hours))

## Explanation speed for the tool (3T6-D7)

One design, 4 targets, climate fixed, 50 background rows, 500 evaluations: median 0.22 s (max 0.55 s, 20 designs).

