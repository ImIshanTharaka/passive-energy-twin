# Learning curve of the deployed models (3T.5b)

Written 2026-12-20 13:59 UTC from learning_curve/oof. Training split only; holdout untouched.

## Decision: **ENOUGH**

| Target | Skill at 75 % (mean) | Skill at 100 % | Gain | Spread of 75 % draws |
|---|---|---|---|---|
| Total cooling | 0.9915 | 0.9938 | +0.0023 | 0.0004 |
| EUI | 0.9909 | 0.9934 | +0.0025 | 0.0003 |
| Peak cooling | 0.9642 | 0.9718 | +0.0076 | 0.0009 |

Rule (plan §3): ENOUGH if every gain < 0.01; MORE_DATA if any gain >= 0.02 and larger than the 75 % draw spread; otherwise ENOUGH_WITH_NOTE.

## Design skill (grouped 5-fold CV by design): mean [min-max] over draws

| Target | 25% (~803 runs) | 50% (~1604 runs) | 75% (~2403 runs) | 100% (~3200 runs) |
|---|---|---|---|---|
| Total cooling | 0.9706 [0.9697-0.9722] | 0.9851 [0.9847-0.9856] | 0.9915 [0.9913-0.9917] | 0.9938 |
| EUI | 0.9688 [0.9680-0.9703] | 0.9842 [0.9836-0.9848] | 0.9909 [0.9908-0.9911] | 0.9934 |
| Lighting | 0.9595 [0.9585-0.9603] | 0.9743 [0.9732-0.9748] | 0.9808 [0.9807-0.9809] | 0.9832 |
| Peak cooling | 0.9320 [0.9306-0.9335] | 0.9551 [0.9535-0.9577] | 0.9642 [0.9636-0.9646] | 0.9718 |

## New-site check (leave one station out, reported only)

Median |station bias| % over the 9 interpolation stations; Nuwara Eliya (beyond the tested climates) in brackets.

| Target | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| Total cooling | 0.76 (21.1) | 1.18 (25.6) | 1.24 (25.7) | 1.49 (29.7) |
| EUI | 0.78 (11.0) | 0.93 (13.4) | 0.96 (13.4) | 1.17 (15.5) |
| Lighting | 0.19 (0.2) | 0.13 (0.0) | 0.10 (0.0) | 0.15 (0.2) |
| Peak cooling | 5.19 (17.7) | 4.55 (19.1) | 4.60 (17.0) | 3.97 (18.2) |
