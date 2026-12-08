# Pilot report (2T.5) — **GO**

Generated 2026-12-08 06:50 by `runner/pilot_report.py`. Plan and rules: `claude/Phase2T.5_Execution_Plan.md` (rules fixed before the pilot, s5).

| check | gate | status |
|---|---|---|
| A1 Reliability (every run of every part) | yes | **PASS** |
| A2 Parser consistency | yes | **PASS** |
| A3 Plausible ranges | yes | **PASS** |
| A4 Climate order (same design, four stations) | yes | **PASS** |
| A5 Strong directions (random designs) | yes | **PASS** |
| A6 Edge cases | yes | **PASS** |
| A7 Peak rule (2T3-D1, 1T-D8) | yes | **PASS** |
| A8 Target roles |  | **INFO** |
| A9 Warm-up |  | **INFO** |
| B1 OAT: every input responds | yes | **PASS** |
| B2 OAT: expected directions | yes | **PASS** |
| C1 Assumption effects (part C) |  | **INFO** |
| C2 Ranking stability (part C) |  | **INFO** |
| D1 Humidity in AC hours (part D) | yes | **ACCEPTED** |
| R1 Run time and disk | yes | **PASS** |

## A1. Reliability (every run of every part) — PASS

| part | batch | expected | ok | failed | build errors | runs with severe | fatal |
|---|---|---|---|---|---|---|---|
| A | `pilot` | 220 | 220 | 0 | 0 | 0 | 0 |
| B | `oat` | 94 | 94 | 0 | 0 | 0 | 0 |
| D | `rh_check` | 4 | 4 | 0 | 0 | 0 | 0 |
| C:setpoint24 | `pilot_setpoint24` | 45 | 45 | 0 | 0 | 0 | 0 |
| C:no_holidays | `pilot_no_holidays` | 45 | 45 | 0 | 0 | 0 | 0 |
| C:daylight_off | `pilot_daylight_off` | 45 | 45 | 0 | 0 | 0 | 0 |
| C:saturday_off | `pilot_saturday_off` | 45 | 45 | 0 | 0 | 0 | 0 |
| C:setback | `pilot_setback` | 45 | 45 | 0 | 0 | 0 | 0 |

## A2. Parser consistency — PASS

- A `pilot`: 220 parsed, **0 problems**, 69 warnings
  - warning kinds: cooling set-point not met (69)
- B `oat`: 94 parsed, **0 problems**, 9 warnings
  - warning kinds: cooling set-point not met (9)
- D `rh_check`: 4 parsed, **0 problems**, 1 warnings
  - warning kinds: cooling set-point not met (1)
- C:setpoint24 `pilot_setpoint24`: 45 parsed, **0 problems**, 22 warnings
  - warning kinds: cooling set-point not met (22)
- C:no_holidays `pilot_no_holidays`: 45 parsed, **0 problems**, 18 warnings
  - warning kinds: cooling set-point not met (18)
- C:daylight_off `pilot_daylight_off`: 45 parsed, **0 problems**, 18 warnings
  - warning kinds: cooling set-point not met (18)
- C:saturday_off `pilot_saturday_off`: 45 parsed, **0 problems**, 18 warnings
  - warning kinds: cooling set-point not met (18)
- C:setback `pilot_setback`: 45 parsed, **0 problems**, 0 warnings

## A3. Plausible ranges — PASS

| station | EUI (kWh/m²·yr) | total cooling (kWh/m²·yr) | operating peak (W/m²) | latent share |
|---|---|---|---|---|
| Colombo | 148.9 – 265.5 | 102.3 – 223.9 | 49.4 – 146.4 | 0.20 – 0.38 |
| Jaffna | 156.1 – 275.1 | 109.5 – 233.5 | 57.2 – 151.0 | 0.22 – 0.41 |
| Ratnapura | 138.0 – 217.6 | 91.4 – 175.9 | 51.4 – 126.8 | 0.22 – 0.41 |
| Nuwara Eliya | 61.8 – 128.4 | 19.3 – 85.8 | 26.3 – 81.8 | 0.15 – 0.45 |

Bands: EUI (kWh/m²·yr) 40–400; total cooling (kWh/m²·yr) 15–350; operating peak (W/m²) 15–250; latent share 0.15–0.50 at Colombo, Jaffna (all 55 pilot designs, min – max).

## A4. Climate order (same design, four stations) — PASS

Median total cooling (kWh/m²·yr): Jaffna 145.9 > Colombo 138.2 > Ratnapura 120.6 > Nuwara Eliya 47.8
- Designs where Nuwara Eliya has the lowest cooling: **55/55**
- Station rank counts (1 = most cooling): Colombo 0/55/0/0; Jaffna 55/0/0/0; Ratnapura 0/0/55/0; Nuwara Eliya 0/0/0/55

## A5. Strong directions (random designs) — PASS

Spearman ρ on the 45 LHS designs per station; a test needs |ρ| ≥ 0.3 with the expected sign at the stated number of stations (with 23 inputs varying together only strong effects are visible).

| target | input | expected | designs | Colombo | Jaffna | Ratnapura | Nuwara Eliya | result |
|---|---|---|---|---|---|---|---|---|
| total cooling | shgc_x_wwr | + | all | +0.44 | +0.46 | +0.49 | +0.47 | ✅ 4/4 |
| total cooling | glazing_shgc | + | all | +0.38 | +0.39 | +0.40 | +0.38 | ✅ 4/3 |
| total cooling | roof_solar_absorptance | + | 1–2 storeys | +0.68 | +0.67 | +0.81 | +0.89 | ✅ 4/3 |

## A6. Edge cases — PASS

| station | E08 cooling | E09 cooling | E08 lighting | E10 lighting | edge runs ok |
|---|---|---|---|---|---|
| Colombo | 139.4 | 166.4 | 12.53 | 14.27 | 10/10 |
| Jaffna | 147.8 | 172.9 | 12.52 | 14.24 | 10/10 |
| Ratnapura | 121.5 | 141.7 | 12.53 | 14.29 | 10/10 |
| Nuwara Eliya | 48.1 | 59.8 | 12.55 | 14.33 | 10/10 |

Rules: E09 (bare RC roof, dark, leaky, heavy walls) needs more cooling than the mid design E08; E10 (reflective glass, VT 0.06) needs more electric lighting than E08.
Highest-cooling edge case per station: Jaffna E03 (218), Colombo E03 (201), Ratnapura E03 (173), Nuwara Eliya E02 (69)

## A7. Peak rule (2T3-D1, 1T-D8) — PASS

- Runs: 220. Peaks in the first hour the rule keeps (start-up pull-down still showing?): **11 %** (limit 50 %)
- Peaks in the run-start week: 0
- Weekday: Mon 63 %, Thu 28 %, Wed 5 %, Fri 3 %, Tue 1 %
- Hour ending: 10 2 %, 11 9 %, 12 3 %, 15 21 %, 16 49 %, 17 16 %
- Month: Mar 28, Apr 125, May 21, Jun 16, Jul 13, Aug 5, Nov 5, Dec 7
- Raw start-up peak / operating peak: median 1.53, max 2.25 (how much the excluded start-up hours would inflate the target)

## A8. Target roles — INFO

- Heating (2T3-D3): max **0.28 kWh/m²·yr** (`pilot_P15_nuwara_eliya`) → diagnostic role confirmed (< 1)
- Lighting spread across the LHS designs (2T3-D4), coefficient of variation: Colombo 9.0 %, Jaffna 9.0 %, Ratnapura 9.0 %, Nuwara Eliya 8.9 % → secondary role confirmed (< 10 %)

## A9. Warm-up — INFO

Runs that did not converge in the warm-up days (50): **0**

## B1. OAT: every input responds — PASS

Inputs that respond: **23/23**

Full table: `outputs/oat/oat_report.md`.

## B2. OAT: expected directions — PASS

Expected directions confirmed: **33/33**

Largest effects on Colombo total cooling (min → max): floor_area -30.4 %, roof_solar_absorptance +22.7 %, glazing_shgc +22.6 %, n_floors -19.5 %, floor_height +10.6 %, wwr_north +9.5 %, roof_u_value +8.6 %, wwr_south +8.2 %

## C1. Assumption effects (part C) — INFO

Change vs the base settings for the 45 pilot LHS designs at Colombo, % (median, min – max):

| variant | total cooling | EUI | operating peak |
|---|---|---|---|
| setpoint24 | +6.0 (+4.4 – +11.5) | +4.6 (+3.4 – +8.9) | +4.4 (+3.1 – +6.9) |
| no_holidays | +4.5 (+3.9 – +5.1) | +4.0 (+3.6 – +4.4) | -0.0 (-2.9 – +1.4) |
| daylight_off | +1.8 (+0.6 – +3.1) | +3.1 (+1.1 – +5.6) | +1.5 (+0.4 – +2.6) |
| saturday_off | -6.2 (-7.1 – -5.4) | -4.9 (-6.1 – -4.2) | +4.0 (+1.3 – +8.1) |
| setback | +24.2 (+16.1 – +47.9) | +18.6 (+12.3 – +40.1) | -10.6 (-19.0 – -4.5) |

## C2. Ranking stability (part C) — INFO

Spearman ρ between the EUI ranking of the designs with the base and with the variant (1 = same order); top-5 = how many of the 5 lowest-EUI designs stay in the top 5. Decision 2T5-D4: ρ < 0.9 → limitation; 24 °C with ρ < 0.8 → reconsider.

| variant | ρ | top-5 overlap | note |
|---|---|---|---|
| setpoint24 | 0.992 | 5/5 |  |
| no_holidays | 1.000 | 5/5 |  |
| daylight_off | 0.997 | 5/5 |  |
| saturday_off | 0.997 | 5/5 |  |
| setback | 0.978 | 5/5 |  |

## D1. Humidity in AC hours (part D) — ACCEPTED

Design E08 (every input mid-range). Hourly zone RH in AC hours (config/operation.yaml). Limit 65 % + 0.5 % control tolerance = 65.5 %. Steady = AC hours without start-up / run-start hours. Gate D1: < 1 % of steady AC hours above 65.5 % in every zone.

| Run | Station | Worst zone: steady hours above | All AC hours above (worst zone) | Max steady RH | Mean steady RH (all zones) |
|---|---|---|---|---|---|
| rh_E08_colombo | colombo | 0.00 % | 0.00 % | 57.9 % | 48.8 % |
| rh_E08_jaffna | jaffna | 0.00 % | 0.00 % | 59.9 % | 49.2 % |
| rh_E08_nuwara_eliya | nuwara_eliya | 1.15 % | 1.00 % | 66.9 % | 53.3 % |
| rh_E08_ratnapura | ratnapura | 0.00 % | 0.00 % | 57.5 % | 49.1 % |

**Accepted exception (2T5-D7: cool upland hours need little cooling, so the ideal-loads system supplies little air and cannot hold 65 % RH exactly (a split AC behaves the same); stated as a limitation).** Bounds: only at nuwara_eliya, < 2 % of steady AC hours, max RH < 68 %.

## R1. Run time and disk — PASS

- EnergyPlus time per run: median 11.0 s, p95 20.4 s, max 22.9 s; IDF build median 0.3 s
- SQL per run: 1.38 MB → campaign ≈ 6.3 GB
- Throughput: 1.5 s/run on 8 workers → 4560 runs ≈ **1.9 h at 8 workers** (limit 4 h)

## Figures

![fig1_targets_by_station.png](report_figures/fig1_targets_by_station.png)
![fig2_design_across_stations.png](report_figures/fig2_design_across_stations.png)
![fig3_spearman_cooling.png](report_figures/fig3_spearman_cooling.png)
![fig4_oat_tornado_colombo.png](report_figures/fig4_oat_tornado_colombo.png)
![fig5_variant_effects.png](report_figures/fig5_variant_effects.png)
