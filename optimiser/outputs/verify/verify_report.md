# Chosen designs checked with EnergyPlus

**O3: PASS** (69 EnergyPlus runs, code `1d99068f44f2af95ef001a48183083c750ca3c91`)

- Part 1, average electricity error 0.53 % (limit 3 %): **PASS**. 50 designs; 0.37 kWh/m2 on average, worst 1.60 %; the model is too low by 0.32 kWh/m2 on balance.
- Part 2, the recommended design uses less electricity than both comparison offices: **PASS**. About equal (win below 1 kWh/m2): colombo_retrofit, jaffna_retrofit, kandy_retrofit, nuwara_eliya_retrofit
- Without a mark: comparison offices 0.47 % electricity error; peak cooling of the designs 1.48 %.

## Savings of the recommended design, from EnergyPlus (the model's value in brackets)

| Case | Typical | Code-minimum | Recommended, kWh/m2 | Saving vs typical | vs code minimum | Cooling saving vs typical | vs code minimum | Payback, years | Life-cycle cost saving | Beats both |
|---|---|---|---|---|---|---|---|---|---|---|
| colombo_new | 97.5 | 84.8 | 81.9 | 16.0 % (17.0) | 3.4 % (4.0) | 28.8 % | 6.0 % | 3.4 | 16.3 % | PASS |
| jaffna_new | 100.1 | 87.4 | 84.3 | 15.9 % (16.8) | 3.6 % (4.2) | 28.1 % | 6.3 % | 3.9 | 15.0 % | PASS |
| kandy_new | 84.7 | 73.3 | 71.9 | 15.1 % (16.2) | 1.9 % (2.8) | 31.7 % | 4.1 % | 2.2 | 17.5 % | PASS |
| nuwara_eliya_new | 61.9 | 55.9 | 54.7 | 11.6 % (13.6) | 2.2 % (4.0) | 40.8 % | 10.7 % | 3.9 | 12.8 % | PASS |
| colombo_retrofit | 97.5 | 84.3 | 83.5 | 14.4 % (15.1) | 1.0 % (1.8) | 26.2 % | 1.5 % | 6.1 | 7.5 % | about equal |
| jaffna_retrofit | 100.1 | 87.1 | 86.6 | 13.5 % (14.0) | 0.6 % (1.3) | 24.2 % | 0.5 % | 6.3 | 6.7 % | about equal |
| kandy_retrofit | 84.7 | 72.8 | 72.3 | 14.6 % (15.4) | 0.7 % (1.6) | 30.2 % | 0.3 % | 6.7 | 7.0 % | about equal |
| nuwara_eliya_retrofit | 61.9 | 55.5 | 55.2 | 10.8 % (12.4) | 0.6 % (2.7) | 36.9 % | 1.5 % | 11.2 | -0.2 % | about equal |
| colombo_new_free_windows | 93.2 | 84.3 | 80.8 | 13.3 % (14.4) | 4.2 % (4.5) | 25.3 % | 6.8 % | 2.1 | 15.9 % | PASS |
| colombo_new_prescriptive | 97.5 | 84.8 | 81.9 | 16.0 % (17.1) | 3.5 % (4.2) | 28.9 % | 6.3 % | 3.4 | 16.3 % | PASS |

## Do the choices survive?

| Case | Average error, % | Same electricity order | Recommended still lowest life-cycle cost of the five | Glass: recommended | other | Other glass: extra life-cycle cost |
|---|---|---|---|---|---|---|
| colombo_new | 0.48 | yes | no: other_glass is 0.22 % cheaper | dgu_selective | solar_lowe_6 | -0.22 % |
| jaffna_new | 0.41 | yes | no: between is 0.07 % cheaper | dgu_selective | solar_lowe_6 | +0.02 % |
| kandy_new | 0.88 | yes | yes | solar_lowe_6 | dgu_selective | +0.99 % |
| nuwara_eliya_new | 1.20 | yes | no: other_glass is 0.44 % cheaper | solar_lowe_6 | coated_blue_6 | -0.44 % |
| colombo_retrofit | 0.15 | yes | yes | solar_lowe_6 | dgu_solar | +0.68 % |
| jaffna_retrofit | 0.16 | yes | yes | solar_lowe_6 | dgu_selective | +0.53 % |
| kandy_retrofit | 0.43 | yes | yes | solar_lowe_6 | dgu_solar | +1.12 % |
| nuwara_eliya_retrofit | 0.94 | yes | yes | coated_blue_6 | coated_green_6 | +0.35 % |
| colombo_new_free_windows | 0.37 | yes | yes | dgu_selective | dgu_solar | +0.06 % |
| colombo_new_prescriptive | 0.30 | yes | yes | dgu_selective | dgu_selective | +0.61 % |

## All runs

| Case | Building | Model, kWh/m2 | EnergyPlus, kWh/m2 | Error | Peak: model | EnergyPlus, W/m2 |
|---|---|---|---|---|---|---|
| colombo_new | cheapest | 87.4 | 88.3 | -0.94 % | 66.7 | 67.3 |
| colombo_new | recommended | 81.5 | 81.9 | -0.51 % | 55.8 | 58.0 |
| colombo_new | lowest_electricity | 80.5 | 80.4 | +0.11 % | 53.5 | 53.9 |
| colombo_new | other_glass | 82.7 | 83.2 | -0.56 % | 58.8 | 59.8 |
| colombo_new | between | 80.7 | 81.0 | -0.26 % | 54.5 | 55.1 |
| colombo_new | typical | 98.1 | 97.5 | +0.64 % | 91.4 | 92.6 |
| colombo_new | code_minimum | 84.9 | 84.8 | +0.12 % | 63.2 | 62.3 |
| jaffna_new | cheapest | 90.2 | 91.1 | -0.89 % | 72.4 | 73.5 |
| jaffna_new | recommended | 83.8 | 84.3 | -0.50 % | 62.0 | 63.7 |
| jaffna_new | lowest_electricity | 83.1 | 82.9 | +0.16 % | 59.9 | 59.2 |
| jaffna_new | other_glass | 85.7 | 86.0 | -0.43 % | 65.1 | 66.8 |
| jaffna_new | between | 83.2 | 83.3 | -0.06 % | 60.2 | 60.2 |
| jaffna_new | typical | 100.8 | 100.1 | +0.64 % | 98.3 | 96.7 |
| jaffna_new | code_minimum | 87.5 | 87.4 | +0.15 % | 68.4 | 68.8 |
| kandy_new | cheapest | 76.6 | 77.3 | -0.90 % | 54.2 | 54.3 |
| kandy_new | recommended | 71.3 | 71.9 | -0.83 % | 47.5 | 46.7 |
| kandy_new | lowest_electricity | 70.2 | 70.8 | -0.83 % | 44.7 | 44.5 |
| kandy_new | other_glass | 70.5 | 71.1 | -0.88 % | 45.0 | 45.1 |
| kandy_new | between | 71.0 | 71.7 | -0.98 % | 47.2 | 46.0 |
| kandy_new | typical | 85.1 | 84.7 | +0.43 % | 77.1 | 78.3 |
| kandy_new | code_minimum | 73.3 | 73.3 | +0.06 % | 50.8 | 49.3 |
| nuwara_eliya_new | cheapest | 58.8 | 58.9 | -0.30 % | 37.0 | 37.7 |
| nuwara_eliya_new | recommended | 53.8 | 54.7 | -1.56 % | 29.4 | 30.5 |
| nuwara_eliya_new | lowest_electricity | 53.6 | 54.4 | -1.47 % | 29.5 | 29.4 |
| nuwara_eliya_new | other_glass | 54.4 | 55.0 | -1.06 % | 31.0 | 31.6 |
| nuwara_eliya_new | between | 53.8 | 54.7 | -1.60 % | 30.2 | 30.1 |
| nuwara_eliya_new | typical | 62.3 | 61.9 | +0.70 % | 49.3 | 51.0 |
| nuwara_eliya_new | code_minimum | 56.1 | 55.9 | +0.29 % | 34.0 | 32.9 |
| colombo_retrofit | cheapest | 86.0 | 86.0 | +0.04 % | 64.5 | 63.5 |
| colombo_retrofit | recommended | 83.3 | 83.5 | -0.27 % | 59.0 | 60.2 |
| colombo_retrofit | lowest_electricity | 80.7 | 80.8 | -0.07 % | 54.4 | 54.7 |
| colombo_retrofit | other_glass | 82.6 | 82.8 | -0.23 % | 58.7 | 58.7 |
| colombo_retrofit | between | 81.0 | 81.1 | -0.14 % | 54.9 | 55.9 |
| colombo_retrofit | typical | 98.0 | 97.5 | +0.55 % | 91.5 | 92.6 |
| colombo_retrofit | code_minimum | 84.8 | 84.3 | +0.55 % | 62.9 | 61.8 |
| jaffna_retrofit | cheapest | 88.8 | 88.7 | +0.11 % | 70.0 | 69.5 |
| jaffna_retrofit | recommended | 86.4 | 86.6 | -0.19 % | 65.5 | 67.4 |
| jaffna_retrofit | lowest_electricity | 83.5 | 83.3 | +0.25 % | 60.6 | 60.7 |
| jaffna_retrofit | other_glass | 84.9 | 84.8 | +0.08 % | 62.2 | 64.1 |
| jaffna_retrofit | between | 83.7 | 83.6 | +0.15 % | 60.8 | 61.9 |
| jaffna_retrofit | typical | 100.5 | 100.1 | +0.42 % | 98.0 | 96.4 |
| jaffna_retrofit | code_minimum | 87.6 | 87.1 | +0.56 % | 68.0 | 68.3 |
| kandy_retrofit | cheapest | 74.6 | 74.7 | -0.14 % | 51.6 | 50.2 |
| kandy_retrofit | recommended | 72.0 | 72.3 | -0.45 % | 46.9 | 47.0 |
| kandy_retrofit | lowest_electricity | 70.3 | 70.8 | -0.70 % | 43.7 | 43.5 |
| kandy_retrofit | other_glass | 71.4 | 71.6 | -0.40 % | 47.1 | 45.4 |
| kandy_retrofit | between | 70.8 | 71.1 | -0.44 % | 45.0 | 44.1 |
| kandy_retrofit | typical | 85.1 | 84.7 | +0.43 % | 77.5 | 78.3 |
| kandy_retrofit | code_minimum | 73.1 | 72.8 | +0.48 % | 50.5 | 48.1 |
| nuwara_eliya_retrofit | cheapest | 56.7 | 56.7 | +0.11 % | 34.1 | 33.6 |
| nuwara_eliya_retrofit | recommended | 54.5 | 55.2 | -1.15 % | 31.0 | 32.0 |
| nuwara_eliya_retrofit | lowest_electricity | 53.9 | 54.3 | -0.77 % | 28.9 | 28.7 |
| nuwara_eliya_retrofit | other_glass | 54.3 | 55.0 | -1.17 % | 30.8 | 31.5 |
| nuwara_eliya_retrofit | between | 54.0 | 54.8 | -1.47 % | 29.0 | 29.6 |
| nuwara_eliya_retrofit | typical | 62.3 | 61.9 | +0.66 % | 49.2 | 51.3 |
| nuwara_eliya_retrofit | code_minimum | 56.0 | 55.5 | +0.96 % | 33.6 | 31.9 |
| colombo_new_free_windows | cheapest | 85.5 | 85.5 | +0.05 % | 63.4 | 63.6 |
| colombo_new_free_windows | recommended | 80.2 | 80.8 | -0.67 % | 55.4 | 56.4 |
| colombo_new_free_windows | lowest_electricity | 79.5 | 79.3 | +0.30 % | 52.3 | 52.3 |
| colombo_new_free_windows | other_glass | 81.1 | 81.7 | -0.76 % | 57.2 | 57.5 |
| colombo_new_free_windows | between | 79.7 | 79.7 | +0.05 % | 52.9 | 53.4 |
| colombo_new_free_windows | typical | 93.8 | 93.2 | +0.63 % | 86.5 | 86.8 |
| colombo_new_free_windows | code_minimum | 84.0 | 84.3 | -0.44 % | 62.5 | 61.3 |
| colombo_new_prescriptive | cheapest | 83.4 | 83.4 | +0.03 % | 60.1 | 60.7 |
| colombo_new_prescriptive | recommended | 81.3 | 81.9 | -0.64 % | 55.9 | 57.8 |
| colombo_new_prescriptive | lowest_electricity | 80.5 | 80.4 | +0.11 % | 53.5 | 53.9 |
| colombo_new_prescriptive | other_glass | 80.7 | 80.9 | -0.25 % | 54.5 | 55.1 |
| colombo_new_prescriptive | between | 81.0 | 81.3 | -0.47 % | 55.6 | 56.5 |
| colombo_new_prescriptive | typical | 98.1 | 97.5 | +0.63 % | 91.5 | 92.6 |
| colombo_new_prescriptive | code_minimum | 84.9 | 84.8 | +0.12 % | 63.2 | 62.3 |
