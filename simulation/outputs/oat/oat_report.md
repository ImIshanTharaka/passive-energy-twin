# One-at-a-time parameter response test (2T.5 part B) — PASS

Baseline = every input at mid-range (n_floors 3); each row changes ONE input min → max (orientation 0 → 90°). Values: (max − min) / baseline, %. Stations: Colombo (hot, humid), Nuwara Eliya (cool upland).

- Inputs that respond (> 0.1 % on cooling, EUI, peak, lighting or a zone group): **23/23** (check B1)
- Expected directions confirmed: **33/33** (check B2)

| input | cooling Col | cooling NE | EUI Col | peak Col | lighting Col | max | expected direction |
|---|---|---|---|---|---|---|---|
| floor_area | -30.38 | -6.07 | -20.57 | -37.28 | +37.64 | 37.64 | — (respond only) |
| aspect_ratio | +7.38 | +7.62 | +5.15 | +10.55 | -6.99 | 10.55 | — (respond only) |
| n_floors | -19.54 | +29.61 | -14.89 | -33.63 | +0.00 | 33.63 | — (respond only) |
| floor_height | +10.58 | +9.19 | +8.02 | +10.69 | -0.54 | 30.93 | ✅ cooling Col ↑ (+10.58%) |
| wall_u_value | +0.15 | -13.68 | +0.12 | +2.77 | +0.00 | 46.96 | ✅ cooling Col ↑ (+0.15%); ✅ cooling NE ↓ (-13.68%) |
| roof_u_value | +8.57 | -14.02 | +6.53 | +21.86 | +0.00 | 21.86 | ✅ cooling Col ↑ (+8.57%) |
| wall_solar_absorptance | +5.72 | +12.62 | +4.36 | +6.28 | +0.00 | 37.97 | ✅ cooling Col ↑ (+5.72%); ✅ cooling NE ↑ (+12.62%) |
| roof_solar_absorptance | +22.67 | +48.93 | +17.28 | +28.01 | +0.00 | 57.32 | ✅ cooling Col ↑ (+22.67%); ✅ cooling NE ↑ (+48.93%) |
| wall_thermal_mass | -0.59 | -2.85 | -0.45 | -0.60 | +0.00 | 12.92 | — (respond only) |
| infiltration_q75 | +3.58 | -2.83 | +2.73 | +0.76 | +0.00 | 6.04 | ✅ cooling Col ↑ (+3.58%); ✅ latent Col ↑ (+12.81%) |
| wwr_north | +9.52 | +23.90 | +7.17 | +6.47 | -1.19 | 121.37 | ✅ north zone Col ↑ (+47.74%); ✅ north zone NE ↑ (+121.37%) |
| wwr_east | +2.30 | +4.60 | +1.73 | +1.33 | -0.41 | 128.21 | ✅ east zone Col ↑ (+36.81%); ✅ east zone NE ↑ (+128.21%) |
| wwr_south | +8.24 | +18.09 | +6.24 | +14.33 | -0.58 | 122.80 | ✅ south zone Col ↑ (+44.29%); ✅ south zone NE ↑ (+122.80%) |
| wwr_west | +1.62 | +3.17 | +1.19 | +1.16 | -0.60 | 106.59 | ✅ west zone Col ↑ (+28.38%); ✅ west zone NE ↑ (+106.59%) |
| glazing_u | -1.84 | -20.64 | -1.40 | +0.61 | +0.00 | 65.31 | — (respond only) |
| glazing_shgc | +22.55 | +54.53 | +16.80 | +23.66 | -5.57 | 138.08 | ✅ cooling Col ↑ (+22.55%); ✅ cooling NE ↑ (+54.53%) |
| vt_shgc_ratio | -0.36 | -0.93 | -0.64 | -0.30 | -5.35 | 5.82 | ✅ lighting Col ↓ (-5.35%); ✅ lighting NE ↓ (-5.82%); ✅ cooling Col ↓ (-0.36%); ✅ cooling NE ↓ (-0.93%) |
| overhang_depth_n | -3.81 | -10.73 | -2.88 | -2.75 | +0.37 | 54.42 | ✅ north zone Col ↓ (-19.23%); ✅ north zone NE ↓ (-54.42%) |
| overhang_depth_e | -1.33 | -2.78 | -1.01 | -0.06 | +0.07 | 76.52 | ✅ east zone Col ↓ (-21.24%); ✅ east zone NE ↓ (-76.52%) |
| overhang_depth_s | -3.19 | -7.47 | -2.42 | -6.21 | +0.12 | 50.24 | ✅ south zone Col ↓ (-17.15%); ✅ south zone NE ↓ (-50.24%) |
| overhang_depth_w | -0.61 | -1.72 | -0.46 | -0.58 | +0.08 | 57.43 | ✅ west zone Col ↓ (-10.68%); ✅ west zone NE ↓ (-57.43%) |
| sidefin_depth | -0.25 | -0.64 | -0.19 | -0.16 | +0.00 | 5.00 | ✅ cooling Col ↓ (-0.25%) |
| orientation | +4.31 | +10.70 | +3.29 | +7.49 | +0.02 | 110.15 | — (respond only) |
