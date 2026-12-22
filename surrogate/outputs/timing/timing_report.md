# Surrogate speed (3T.7)

2026-12-21T13:08:06.658467+00:00 · Apple M4 · 10 cores · torch threads 1 · commit `6245cdf9876b0c9a0549b4a6d7a188d6f63586d6`

Timed path (what the tool runs): domain_check → engineer → network → peak → ranges.

Model load 0.45 s; ranges and domain check 0.01 s.

| One design, median (ms) | p95 (ms) | Batch 10,000 (designs/s) | Batch 100,000 (designs/s) |
|---|---|---|---|
| 8.3 | 8.5 | 65,444 | 70,469 |

Where the time goes (median seconds): one design — domain_check 4.8 ms, features 1.3 ms, model_network 0.2 ms, model_peak 1.1 ms, ranges 0.9 ms; 10,000 designs — domain_check 0.101 s, features 0.003 s, model_network 0.015 s, model_peak 0.026 s, ranges 0.003 s.

Speed-up vs EnergyPlus: 1,951× for one design (16.1 s per run); 155,031× in batch (2.2 s per run in the parallel campaign).

**S8 PASS** (one design ≤ 50 ms and batch of 100,000 ≥ 10,000 designs/s).
