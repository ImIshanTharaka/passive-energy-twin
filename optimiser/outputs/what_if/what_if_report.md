# What if a money assumption is wrong?

**O4: PASS** (130 tests, limit 1 %, code `1d99068f44f2af95ef001a48183083c750ca3c91`). Largest: 0.75 % (jaffna_new, years_10).

Extra life-cycle cost (%) of keeping our design instead of the best one under the changed assumption:

| What if | colombo_new | jaffna_new | kandy_new | nuwara_eliya_new | colombo_retrofit | jaffna_retrofit | kandy_retrofit | nuwara_eliya_retrofit | colombo_new_free_windows | colombo_new_prescriptive |
|---|---|---|---|---|---|---|---|---|---|---|
| Electricity price -25 % | 0.13 | 0.44 | 0.03 | 0.08 | 0.12 | 0.03 | 0.10 | 0.06 | 0.04 | 0.03 |
| Electricity price -10 % | 0.00 | 0.12 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Electricity price +10 % | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| Electricity price +25 % | 0.02 | 0.00 | 0.00 | 0.00 | 0.06 | 0.05 | 0.05 | 0.01 | 0.03 | 0.02 |
| AC efficiency (COP) 2.5 | 0.04 | 0.00 | 0.10 | 0.09 | 0.04 | 0.03 | 0.03 | 0.01 | 0.09 | 0.03 |
| AC efficiency (COP) 4 | 0.03 | 0.32 | 0.05 | 0.13 | 0.09 | 0.04 | 0.07 | 0.05 | 0.05 | 0.06 |
| Discount rate 4 % | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.01 | 0.00 | 0.00 | 0.00 |
| Discount rate 8 % | 0.02 | 0.28 | 0.01 | 0.00 | 0.07 | 0.01 | 0.05 | 0.00 | 0.01 | 0.01 |
| 10 years | 0.35 | 0.75 | 0.07 | 0.25 | 0.24 | 0.12 | 0.25 | 0.26 | 0.25 | 0.05 |
| 30 years | 0.01 | 0.00 | 0.00 | 0.00 | 0.04 | 0.04 | 0.04 | 0.01 | 0.01 | 0.01 |
| Glass and insulation price -30 % | 0.01 | 0.01 | 0.29 | 0.00 | 0.04 | 0.14 | 0.00 | 0.00 | 0.00 | 0.03 |
| Glass and insulation price +30 % | 0.52 | 0.73 | 0.00 | 0.28 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.01 |
| AC plant cost -50 % | 0.20 | 0.37 | 0.04 | 0.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.11 | 0.00 |

## Another glass would be the best one in 24 of 130 tests

| Case | Our glass | Best glass instead | Under |
|---|---|---|---|
| colombo_new | dgu_selective | solar_lowe_6 | Electricity price -25 %; AC efficiency (COP) 4; Discount rate 8 %; 10 years; Glass and insulation price +30 %; AC plant cost -50 % |
| jaffna_new | dgu_selective | solar_lowe_6 | Electricity price -25 %; Electricity price -10 %; AC efficiency (COP) 4; Discount rate 8 %; 10 years; Glass and insulation price +30 %; AC plant cost -50 % |
| kandy_new | solar_lowe_6 | dgu_selective | Glass and insulation price -30 % |
| nuwara_eliya_new | solar_lowe_6 | coated_blue_6 | Electricity price -25 %; AC efficiency (COP) 4; Discount rate 8 %; 10 years; Glass and insulation price +30 %; AC plant cost -50 % |
| colombo_retrofit | solar_lowe_6 | dgu_selective | Glass and insulation price -30 % |
| jaffna_retrofit | solar_lowe_6 | dgu_selective | Glass and insulation price -30 % |
| colombo_new_free_windows | dgu_selective | solar_lowe_6 | 10 years; Glass and insulation price +30 % |

Another roof insulation thickness would be the best one in 0 tests.
