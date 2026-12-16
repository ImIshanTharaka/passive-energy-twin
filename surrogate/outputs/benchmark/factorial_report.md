# Features x tuning — 2 x 2 factorial (3T.3 run E)

Planned before any 3T.3 run (3T3-D7, config `benchmark_3t3.factorial`). The 3-column grid of run A/C measures the feature gain before tuning and the tuning gain after the features, so the two are confounded by order and by the skill ceiling. Adding 'tuned on R' gives both orders. Same budgets, search spaces, sampler, objective and folds as run B. Reported only — no effect on the selection or the gate.

**Relative gain** = share of the remaining error removed = (skill after − skill before) / (1 − skill before).

## 1. Grouped-CV design skill — the four cells

| model | target | R untuned | R tuned | F-D untuned | F-D tuned |
|---|---|---|---|---|---|
| Random forest | Cooling | 0.740 | 0.774 | 0.873 | 0.883 |
| Random forest | EUI | 0.736 | 0.773 | 0.870 | 0.879 |
| Random forest | Peak cooling | 0.759 | 0.804 | 0.904 | 0.909 |
| XGBoost | Cooling | 0.858 | 0.934 | 0.924 | 0.973 |
| XGBoost | EUI | 0.855 | 0.928 | 0.925 | 0.971 |
| XGBoost | Peak cooling | 0.874 | 0.946 | 0.931 | 0.972 |
| LightGBM | Cooling | 0.894 | 0.951 | 0.947 | 0.973 |
| LightGBM | EUI | 0.890 | 0.946 | 0.948 | 0.971 |
| LightGBM | Peak cooling | 0.910 | 0.933 | 0.952 | 0.973 |
| Gaussian process | Cooling | 0.941 | — | 0.959 | — |
| Gaussian process | EUI | 0.938 | — | 0.961 | — |
| Gaussian process | Peak cooling | 0.960 | — | 0.964 | — |
| Neural network (MLP) | Cooling | 0.987 | 0.990 | 0.993 | 0.994 |
| Neural network (MLP) | EUI | 0.987 | 0.989 | 0.992 | 0.993 |
| Neural network (MLP) | Peak cooling | 0.979 | 0.983 | 0.984 | 0.986 |

The GPR has no Optuna tuning (3T3-D4), so only its untuned cells exist.

## 2. Feature effect, both orders

| model | target | gain untuned | gain tuned | rel. untuned | rel. tuned |
|---|---|---|---|---|---|
| Random forest | Cooling | 0.132 | 0.109 | 51 % | 48 % |
| Random forest | EUI | 0.133 | 0.106 | 51 % | 47 % |
| Random forest | Peak cooling | 0.145 | 0.105 | 60 % | 54 % |
| XGBoost | Cooling | 0.066 | 0.039 | 47 % | 59 % |
| XGBoost | EUI | 0.070 | 0.043 | 48 % | 60 % |
| XGBoost | Peak cooling | 0.057 | 0.025 | 45 % | 47 % |
| LightGBM | Cooling | 0.053 | 0.022 | 50 % | 44 % |
| LightGBM | EUI | 0.058 | 0.025 | 53 % | 47 % |
| LightGBM | Peak cooling | 0.042 | 0.040 | 47 % | 60 % |
| Gaussian process | Cooling | 0.018 | — | 31 % | — % |
| Gaussian process | EUI | 0.023 | — | 37 % | — % |
| Gaussian process | Peak cooling | 0.004 | — | 10 % | — % |
| Neural network (MLP) | Cooling | 0.005 | 0.004 | 42 % | 39 % |
| Neural network (MLP) | EUI | 0.006 | 0.004 | 42 % | 39 % |
| Neural network (MLP) | Peak cooling | 0.005 | 0.003 | 22 % | 18 % |

## 3. Tuning effect, both orders

| model | target | gain on R | gain on F-D | rel. on R | rel. on F-D |
|---|---|---|---|---|---|
| Random forest | Cooling | 0.033 | 0.011 | 13 % | 8 % |
| Random forest | EUI | 0.036 | 0.009 | 14 % | 7 % |
| Random forest | Peak cooling | 0.045 | 0.005 | 19 % | 5 % |
| XGBoost | Cooling | 0.076 | 0.049 | 53 % | 65 % |
| XGBoost | EUI | 0.073 | 0.046 | 50 % | 61 % |
| XGBoost | Peak cooling | 0.072 | 0.040 | 57 % | 59 % |
| LightGBM | Cooling | 0.057 | 0.025 | 54 % | 48 % |
| LightGBM | EUI | 0.056 | 0.023 | 51 % | 45 % |
| LightGBM | Peak cooling | 0.023 | 0.021 | 26 % | 43 % |
| Neural network (MLP) | Cooling | 0.003 | 0.001 | 20 % | 16 % |
| Neural network (MLP) | EUI | 0.003 | 0.001 | 19 % | 15 % |
| Neural network (MLP) | Peak cooling | 0.004 | 0.002 | 20 % | 15 % |

## 4. Means over the 3 primary targets (models tuned by Optuna)

| model | features rel. (untuned → tuned order) | tuning rel. (on R → on F-D) | both together rel. |
|---|---|---|---|
| Random forest | 54 % → 50 % | 15 % → 7 % | 57 % |
| XGBoost | 47 % → 55 % | 54 % → 62 % | 80 % |
| LightGBM | 50 % → 50 % | 43 % → 45 % | 73 % |
| Neural network (MLP) | 35 % → 32 % | 19 % → 15 % | 45 % |
