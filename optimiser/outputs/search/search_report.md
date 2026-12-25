# Search: check of the saved output

Code commit of the search: `a8ca639f1989f43a08f259482c7404374dc7fb3a`

- **O1, all listed designs obey the rules: PASS** (18272 designs, each checked by a separate calculation)
- **O2, the search is good: PASS**

Share of the merged list's quality score, middle run of each method:

| Case | Designs | NSGA-II | NSGA-II, worst run | GA | Random | Beats even the best random run | One run alone: extra life-cycle cost, median / worst | O1 | O2 |
|---|---|---|---|---|---|---|---|---|---|
| colombo_new | 2156 | 99.7% | 98.8% | 99.3% | 94.8% | yes | 0.01 % / 0.11 % | PASS | PASS |
| jaffna_new | 2171 | 99.9% | 99.4% | 99.2% | 94.4% | yes | 0.00 % / 0.02 % | PASS | PASS |
| kandy_new | 1610 | 99.8% | 98.4% | 99.0% | 90.1% | yes | -0.01 % / 0.01 % | PASS | PASS |
| nuwara_eliya_new | 1166 | 99.6% | 96.1% | 99.3% | 90.5% | yes | -0.01 % / 0.03 % | PASS | PASS |
| colombo_retrofit | 2306 | 99.9% | 99.8% | 99.6% | 96.7% | yes | 0.00 % / 0.00 % | PASS | PASS |
| jaffna_retrofit | 2343 | 99.9% | 99.8% | 99.4% | 96.8% | yes | 0.00 % / 0.01 % | PASS | PASS |
| kandy_retrofit | 1929 | 99.9% | 99.9% | 99.1% | 94.6% | yes | -0.00 % / 0.01 % | PASS | PASS |
| nuwara_eliya_retrofit | 1295 | 98.3% | 98.1% | 99.4% | 94.3% | yes | 0.01 % / 0.02 % | PASS | PASS |
| colombo_new_free_windows | 1710 | 99.8% | 99.3% | 98.7% | 77.1% | yes | -0.00 % / 0.02 % | PASS | PASS |
| colombo_new_prescriptive | 1586 | 99.9% | 98.0% | 99.2% | 91.1% | yes | -0.01 % / 0.13 % | PASS | PASS |

A negative extra cost is possible: life-cycle cost also counts peak cooling, which is not a goal of the search.

Recommended designs (lowest life-cycle cost). Overhangs by true direction. Predicted by the surrogate, not yet checked with EnergyPlus.

| Case | Wall | Paint | Roof insulation | Roof finish | Glass | Overhangs, m | Electricity, kWh/m2 | Construction, Rs/m2 | Life-cycle, Rs/m2 | Saving vs typical | vs code minimum | Payback, years |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colombo_new | hollow_block_150 | white | xps_25 | cool_high | dgu_selective | S 0.69, W 0.67, N 0.13, E 0.90 | 81.5 | 12,888 | 79,772 | 17.0 % | 4.0 % | 3.2 |
| jaffna_new | hollow_block_200 | white | xps_25 | cool_high | dgu_selective | S 0.92, W 1.10, N 0.52, E 1.09 | 83.8 | 13,431 | 83,587 | 16.8 % | 4.2 % | 3.6 |
| kandy_new | hollow_block_150 | white | xps_25 | cool_high | solar_lowe_6 | S 0.86, W 1.19, N 0.59, E 1.17 | 71.3 | 11,299 | 69,526 | 16.2 % | 2.8 % | 2.1 |
| nuwara_eliya_new | hollow_block_150 | white | xps_25 | cool_high | solar_lowe_6 | N 0.84, E 1.22, S 1.02, W 0.86 | 53.8 | 11,367 | 53,579 | 13.6 % | 4.0 % | 3.5 |
| colombo_retrofit | existing | white | xps_25 | cool_high | solar_lowe_6 | N 0.28, E 1.03, S 0.70, W 0.38 | 83.3 | 5,844 | 62,486 | 15.1 % | 1.8 % | 5.9 |
| jaffna_retrofit | existing | white | xps_25 | cool_high | solar_lowe_6 | N 0.11, E 1.02, S 0.62, W 0.29 | 86.4 | 5,700 | 64,833 | 14.0 % | 1.3 % | 5.9 |
| kandy_retrofit | existing | white | xps_25 | cool_high | solar_lowe_6 | N 0.33, E 0.81, S 0.59, W 0.38 | 72.0 | 5,750 | 54,447 | 15.4 % | 1.6 % | 6.4 |
| nuwara_eliya_retrofit | existing | white | xps_25 | cool_high | coated_blue_6 | N 0.67, E 1.16, S 0.97, W 0.56 | 54.5 | 5,428 | 42,099 | 12.4 % | 2.7 % | 10.3 |
| colombo_new_free_windows | hollow_block_200 | white | xps_25 | cool_high | dgu_selective | S 0.71, W 0.87, N 0.32, E 0.84 | 80.2 | 9,243 | 75,322 | 14.4 % | 4.5 % | 1.9 |
| colombo_new_prescriptive | hollow_block_150 | white | xps_25 | cool_high | dgu_selective | S 0.68, W 0.73, N 0.28, E 1.05 | 81.3 | 12,973 | 79,790 | 17.1 % | 4.2 % | 3.3 |
