# Likely range of electricity (step 5.2)

Built by `optimiser/ranges.py` from the saved predictions of 3T.5. No new simulation or training. Level 90 %.

**Coverage** = the share of buildings whose EnergyPlus result falls inside the range; the aim is 90 %, accepted 85 to 95 % as in 3T.5.
*Practice*: the group being scored never helps to set its own range. *Unseen*: the locked test designs of 3T.7, looked at after the range was fixed.

| COP | Case | Range, kWh/m² | Coverage, practice | Stations outside 85–95 % | Coverage, unseen (n) | Form by the 3T.5 rule |
|---|---|---|---|---|---|---|
| 2 | known station | ± 1.43 | 90.0% | 1 of 10 | 93.5% (200) | fixed amount |
| 2 | new site | ± 3.77 | 86.9% | 8 of 9 | 99.2% (360) | fixed amount |
| 2.5 | known station | ± 1.16 | 90.0% | 1 of 10 | 93.5% (200) | fixed amount |
| 2.5 | new site | ± 3.01 | 87.3% | 8 of 9 | 99.4% (360) | fixed amount |
| 3 | known station | ± 0.99 | 90.0% | 1 of 10 | 93.5% (200) | fixed amount |
| 3 | new site | ± 2.50 | 87.4% | 8 of 9 | 99.4% (360) | fixed amount |
| 4 | known station | ± 0.79 | 90.0% | 1 of 10 | 94.5% (200) | fixed amount |
| 4 | new site | ± 1.87 | 87.6% | 8 of 9 | 99.4% (360) | fixed amount |
| 6 | known station | ± 0.60 | 89.7% | 1 of 10 | 93.5% (200) | fixed amount |
| 6 | new site | ± 1.24 | 87.8% | 8 of 9 | 99.4% (360) | fixed amount |
| 10 | known station | ± 0.46 | 89.5% | 0 of 10 | 94.5% (200) | fixed amount |
| 10 | new site | ± 0.76 | 88.1% | 7 of 9 | 99.4% (360) | percentage |

## Unseen designs by station, COP 3

| Station | Case | Buildings | Coverage | Mean error, kWh/m² |
|---|---|---|---|---|
| badulla | new site | 120 | 100% | +0.38 |
| kurunegala | new site | 120 | 98% | +1.13 |
| mannar | new site | 120 | 100% | +0.58 |
| batticaloa | known station | 20 | 95% | +0.07 |
| colombo | known station | 20 | 100% | -0.19 |
| diyatalawa | known station | 20 | 90% | +0.05 |
| galle | known station | 20 | 95% | +0.10 |
| hambantota | known station | 20 | 85% | +0.17 |
| jaffna | known station | 20 | 100% | -0.11 |
| kandy | known station | 20 | 90% | +0.11 |
| nuwara_eliya | known station | 20 | 90% | -0.05 |
| ratnapura | known station | 20 | 95% | +0.27 |
| trincomalee | known station | 20 | 95% | +0.21 |
