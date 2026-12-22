# Deployed surrogate

Registry built 2026-12-22T11:42:37.791929+00:00 from commit `574a1087efc713e6689f018db5554ce6aa90ae8f`. **PASS**

| Output | Unit | Model file | SHA-256 | 90 % range, training station (±) | 90 % range, new site (±) |
|---|---|---|---|---|---|
| Total cooling | kWh/m² | `network.pkl` (1.3 MB) | f1ad8ad7d499… | 2.74 | 7.76 |
| EUI | kWh/m² | `network.pkl` (1.3 MB) | f1ad8ad7d499… | 2.80 | 7.60 |
| Peak cooling | W/m² | `peak.pkl` (4.3 MB) | 4fde6853fdf9… | 3.92 | 6.98 |
| Lighting | kWh/m² | `network.pkl` (1.3 MB) | f1ad8ad7d499… | 0.24 | 0.21 |

| Check | Result |
|---|---|
| 13 stations at the expected level | PASS |
| every value inside its range | PASS |
| values-only path gives the same numbers | PASS |
| one design <= 50 ms | PASS |
| largest batch >= 10,000 designs/s | PASS |

Load time 0.95 s.

| Call | One design, median (ms) | p95 (ms) | 10,000 designs (designs/s) | 100,000 designs (designs/s) |
|---|---|---|---|---|
| values + ranges + flags + messages | 7.8 | 8.0 | 55,115 | 91,926 |
| values only (optimiser) | 6.2 | 6.4 | 61,781 | 96,542 |
