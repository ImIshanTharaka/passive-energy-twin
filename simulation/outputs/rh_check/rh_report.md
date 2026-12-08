# Humidity check (2T.5 part D) — FAIL

Design E08 (every input mid-range). Hourly zone RH in AC hours (config/operation.yaml). Limit 65 % + 0.5 % control tolerance = 65.5 %. Steady = AC hours without start-up / run-start hours. Gate D1: < 1 % of steady AC hours above 65.5 % in every zone.

| Run | Station | Worst zone: steady hours above | All AC hours above (worst zone) | Max steady RH | Mean steady RH (all zones) |
|---|---|---|---|---|---|
| rh_E08_colombo | colombo | 0.00 % | 0.00 % | 57.9 % | 48.8 % |
| rh_E08_jaffna | jaffna | 0.00 % | 0.00 % | 59.9 % | 49.2 % |
| rh_E08_nuwara_eliya | nuwara_eliya | 1.15 % | 1.00 % | 66.9 % | 53.3 % |
| rh_E08_ratnapura | ratnapura | 0.00 % | 0.00 % | 57.5 % | 49.1 % |
