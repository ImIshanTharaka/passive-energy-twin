# Prediction ranges and applicability check (3T.5)

Built 2026-12-19T10:51:37+00:00 UTC, dataset sha256 `b957100c7494…`, config MD5 `95098891…`. Level 90%; plain split-conformal; coverage band 0.85–0.95 (gate S7, judged in 3T.7).

## 1. Gap run (network out-of-fold predictions incl. lighting)

- grouped: 36000 rows, 99 s; reproduction: cooling_total_kwh_m2 yes (max rel. diff 2.2e-16), eui_kwh_m2 yes (max rel. diff 2.2e-16)
- loco: 36000 rows, 188 s; reproduction: cooling_total_kwh_m2 yes (max rel. diff 2.2e-16), eui_kwh_m2 yes (max rel. diff 2.2e-16)
- Lighting, grouped design skill: 0.983

## 2. Chosen form and deployed quantiles

| Target | Range type | Form (reason) | q | Coverage (nested) | Median width | Stations outside band |
|---|---|---|---|---|---|---|
| Total cooling | known station, new design | absolute (fewer stations outside the coverage band) | ± 2.74 kWh/m² | 0.900 | 5.49 kWh/m² (4.2 %) | 1/10 (nuwara_eliya) |
| Total cooling | new site (station left out) | absolute (fewer stations outside the coverage band) | ± 7.76 kWh/m² | 0.868 | 16.04 kWh/m² (11.7 %) | 8/9 (batticaloa,colombo,diyatalawa,galle,hambantota,kandy,ratnapura,trincomalee) |
| EUI | known station, new design | absolute (fewer stations outside the coverage band) | ± 2.80 kWh/m² | 0.900 | 5.60 kWh/m² (3.2 %) | 1/10 (nuwara_eliya) |
| EUI | new site (station left out) | absolute (same stations outside the band; smaller median width) | ± 7.60 kWh/m² | 0.869 | 15.87 kWh/m² (8.8 %) | 9/9 (batticaloa,colombo,diyatalawa,galle,hambantota,jaffna,kandy,ratnapura,trincomalee) |
| Peak cooling | known station, new design | absolute (fewer stations outside the coverage band) | ± 3.92 W/m² | 0.899 | 7.84 W/m² (11.1 %) | 0/10 |
| Peak cooling | new site (station left out) | absolute (fewer stations outside the coverage band) | ± 6.98 W/m² | 0.896 | 13.97 W/m² (19.5 %) | 4/9 (batticaloa,colombo,galle,jaffna) |
| Lighting | known station, new design | absolute (same stations outside the band; smaller median width) | ± 0.24 kWh/m² | 0.900 | 0.47 kWh/m² (3.7 %) | 0/10 |
| Lighting | new site (station left out) | absolute (fewer stations outside the coverage band) | ± 0.21 kWh/m² | 0.900 | 0.41 kWh/m² (3.3 %) | 0/9 |

## 3. Both forms (nested evaluation)

| Target | Range type | Form | Coverage | Median width | Median width % | Stations outside band |
|---|---|---|---|---|---|---|
| Total cooling | known station, new design | absolute ✓ | 0.900 | 5.49 | 4.2 | 1/10 |
| Total cooling | known station, new design | relative | 0.899 | 7.14 | 5.4 | 9/10 |
| Total cooling | new site (station left out) | absolute ✓ | 0.868 | 16.04 | 11.7 | 8/9 |
| Total cooling | new site (station left out) | relative | 0.889 | 26.84 | 19.9 | 9/9 |
| EUI | known station, new design | absolute ✓ | 0.900 | 5.60 | 3.2 | 1/10 |
| EUI | known station, new design | relative | 0.899 | 6.26 | 3.6 | 6/10 |
| EUI | new site (station left out) | absolute ✓ | 0.869 | 15.87 | 8.8 | 9/9 |
| EUI | new site (station left out) | relative | 0.887 | 20.96 | 11.7 | 9/9 |
| Peak cooling | known station, new design | absolute ✓ | 0.899 | 7.84 | 11.1 | 0/10 |
| Peak cooling | known station, new design | relative | 0.899 | 8.04 | 11.4 | 4/10 |
| Peak cooling | new site (station left out) | absolute ✓ | 0.896 | 13.97 | 19.5 | 4/9 |
| Peak cooling | new site (station left out) | relative | 0.893 | 13.51 | 19.1 | 5/9 |
| Lighting | known station, new design | absolute ✓ | 0.900 | 0.47 | 3.7 | 0/10 |
| Lighting | known station, new design | relative | 0.900 | 0.49 | 3.8 | 0/10 |
| Lighting | new site (station left out) | absolute ✓ | 0.900 | 0.41 | 3.3 | 0/9 |
| Lighting | new site (station left out) | relative | 0.900 | 0.44 | 3.4 | 1/9 |

## 4. Coverage per station (chosen form)

**known station, new design**

| Station | Total cooling | EUI | Peak cooling | Lighting |
|---|---|---|---|---|
| batticaloa | 0.895 | 0.895 | 0.890 | 0.922 |
| colombo | 0.930 | 0.927 | 0.915 | 0.885 |
| diyatalawa | 0.860 | 0.863 | 0.870 | 0.902 |
| galle | 0.930 | 0.930 | 0.922 | 0.895 |
| hambantota | 0.905 | 0.902 | 0.912 | 0.902 |
| jaffna | 0.895 | 0.897 | 0.895 | 0.875 |
| kandy | 0.922 | 0.922 | 0.875 | 0.930 |
| nuwara_eliya | 0.835 | 0.833 | 0.892 | 0.897 |
| ratnapura | 0.920 | 0.917 | 0.930 | 0.907 |
| trincomalee | 0.905 | 0.912 | 0.892 | 0.887 |

**new site (station left out)**

| Station | Total cooling | EUI | Peak cooling | Lighting |
|---|---|---|---|---|
| batticaloa | 0.983 | 0.983 | 0.965 | 0.915 |
| colombo | 0.990 | 0.988 | 0.830 | 0.892 |
| diyatalawa | 0.223 | 0.260 | 0.922 | 0.885 |
| galle | 0.985 | 0.985 | 0.985 | 0.892 |
| hambantota | 0.735 | 0.718 | 0.905 | 0.927 |
| jaffna | 0.950 | 0.953 | 0.760 | 0.890 |
| kandy | 0.985 | 0.983 | 0.880 | 0.932 |
| ratnapura | 0.960 | 0.958 | 0.950 | 0.858 |
| trincomalee | 1.000 | 1.000 | 0.868 | 0.907 |

**known-station range used at a new site**

| Station | Total cooling | EUI | Peak cooling | Lighting |
|---|---|---|---|---|
| batticaloa | 0.665 | 0.667 | 0.833 | 0.932 |
| colombo | 0.915 | 0.915 | 0.627 | 0.917 |
| diyatalawa | 0.013 | 0.020 | 0.623 | 0.917 |
| galle | 0.688 | 0.690 | 0.910 | 0.907 |
| hambantota | 0.068 | 0.075 | 0.335 | 0.930 |
| jaffna | 0.385 | 0.385 | 0.217 | 0.912 |
| kandy | 0.733 | 0.728 | 0.705 | 0.943 |
| ratnapura | 0.775 | 0.780 | 0.765 | 0.887 |
| trincomalee | 0.680 | 0.690 | 0.470 | 0.922 |

**new-site range at Nuwara Eliya (beyond the tested climates)**

| Station | Total cooling | EUI | Peak cooling | Lighting |
|---|---|---|---|---|
| nuwara_eliya | 0.025 | 0.022 | 0.400 | 0.877 |

## 5. S7 preview (CV stage; binding test on the holdout in 3T.7)

- Total cooling: standard-range coverage 0.900 → inside 0.85–0.95
- EUI: standard-range coverage 0.900 → inside 0.85–0.95
- Peak cooling: standard-range coverage 0.899 → inside 0.85–0.95
- Lighting: standard-range coverage 0.900 → inside 0.85–0.95

## 6. Applicability check

| Station | Role | Level | Level as a new site | Outside the box on |
|---|---|---|---|---|
| batticaloa | training | training | new_site |  |
| colombo | training | training | new_site |  |
| diyatalawa | training | training | new_site |  |
| galle | training | training | new_site |  |
| hambantota | training | training | new_site |  |
| jaffna | training | training | new_site |  |
| kandy | training | training | new_site |  |
| nuwara_eliya | training | training | outside | ac_enth_excess,ac_cool_dh25 |
| ratnapura | training | training | new_site |  |
| trincomalee | training | training | new_site |  |
| badulla | held-out | new_site | new_site |  |
| kurunegala | held-out | new_site | new_site |  |
| mannar | held-out | new_site | new_site |  |
