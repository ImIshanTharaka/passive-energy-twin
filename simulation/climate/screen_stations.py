#!/usr/bin/env python3
"""
screen_stations.py - Quality screen and climate indices for the Study 2
candidate stations (Phase 2T.1e).

Reads config/climate_candidates.yaml and the files downloaded to
climate/epw_candidates/ by:

    python climate/download_epw.py --config config/climate_candidates.yaml \
        --out-dir climate/epw_candidates

For every candidate it applies the quality rules Q1-Q6 fixed in
claude/Phase2T.1_Execution_Plan.md (section 3) BEFORE anyone looked at the
data, computes the 7 Study 1 climate features, the 5 Study 2 candidate
tropical indices and the diagnostics, and writes:

    climate/inventory/screening_table.csv   one row per candidate
    climate/inventory/screening_tables.md   generated tables (the plain-
                                            language report is written by
                                            hand on top of these)
    climate/inventory/figures/climate_map.png
                                            all candidates on two climate
                                            planes, by group / EEBC zone

With --training k1,k2,... it also runs the envelope rule S2 for a proposed
training set: every Sri Lankan station that passed quality must lie inside
the training [min, max] on all 12 indices; stations within 5 % of the range
of an edge are flagged.

QUALITY RULES (a candidate failing any one is rejected)
-------------------------------------------------------
  Q1  8,760 hourly rows, one data period        (parser; raises otherwise)
  Q2  no gap > 6 h in any parsed field           (parser; raises otherwise)
  Q3  <= 1 % of hours (88) substituted per field (missing + out of range)
  Q4  period of record equals the set's common TMYx version
  Q5  plausible: annual GHI 1,300-2,300 kWh/m2, mean RH 40-95 %,
      header WMO equals the configured WMO
  Q6  .stat present; HDD18 and CDD10 agree with EnergyPlus within 1
  Q7  (added 30 Nov 2026 after the warm hill-station files were found;
      decision 2T1-D8) stations >= 500 m: file mean annual temperature within
      +/-2 degC of a published long-term mean (climate/published_normals.csv).
      Analogue stations failing it are rejected. Sri Lankan stations failing
      it are kept and the bias is reported (2T1-D9). A station >= 500 m with
      no published mean is "not checked" and must not be selected for training.

Run:  python climate/screen_stations.py [--training k1,k2,...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import climate_features as C   # type: ignore
from epw_parser import EPWParseError, parse_epw   # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_CONFIG = REPO_ROOT / "config" / "climate_candidates.yaml"
CANDIDATE_DIR = REPO_ROOT / "climate" / "epw_candidates"
INVENTORY_DIR = REPO_ROOT / "climate" / "inventory"

# ---- Quality thresholds (Phase 2T.1 plan section 3; agreed 30 Nov 2026) ----
MAX_SUBSTITUTED_FRACTION = 0.01          # Q3, decision 2T1-D2
GHI_RANGE_KWH = (1300.0, 2300.0)         # Q5
RH_RANGE_PCT = (40.0, 95.0)              # Q5
STAT_TOLERANCE = C.STAT_TOLERANCE        # Q6, same as Study 1
Q7_MIN_ELEVATION_M = 500.0               # Q7 applies at or above this
Q7_TOLERANCE_C = 2.0                     # Q7, decision 2T1-D8
NORMALS_CSV = Path(__file__).resolve().parent / "published_normals.csv"

# ---- Selection constants (plan section 5) ----------------------------------
EDGE_FRACTION = 0.05                     # S2: flag if within 5 % of an edge
NEAR_DUPLICATE_FRACTION = 0.25           # S3: same rule as coverage_report.py

ALL_INDICES: tuple[str, ...] = (*C.CONTINUOUS_FEATURES, *C.TROPICAL_CANDIDATES)

GROUP_ORDER = ("sri_lanka", "regional", "highland")
GROUP_LABEL = {"sri_lanka": "Sri Lanka", "regional": "Regional tropical lowland",
               "highland": "Tropical highland analogue"}
EEBC_LABEL = {"warm-humid": "Sri Lanka: warm-humid", "warm-dry": "Sri Lanka: warm-dry",
              "mixed": "Sri Lanka: mixed", "upland": "Sri Lanka: upland"}


@dataclass
class Screened:
    key: str
    entry: dict
    passed: bool = False
    reasons: list[str] = field(default_factory=list)
    values: dict[str, float] = field(default_factory=dict)
    info: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

def common_vintage(provenance_path: Path) -> str:
    """The TMYx version the download step applied to every file."""
    vintage = json.loads(provenance_path.read_text())["vintage"]     # "TMYx.2011-2025"
    return vintage.split(".", 1)[1] if "." in vintage else vintage


def load_normals(path: Path = NORMALS_CSV) -> dict[str, dict]:
    """Published long-term mean temperatures for rule Q7, with their sources."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        rows = {r["key"]: r for r in csv.DictReader(fh)}
    for key, r in rows.items():
        r["published_mean_c"] = float(r["published_mean_c"])
        if not r.get("source") or not r.get("url"):
            raise ValueError(f"published_normals.csv: {key} has no source")
    return rows


def q7_check(key: str, group: str, elevation: float, file_mean: float,
             normals: dict[str, dict]) -> tuple[str, float | None, str | None]:
    """Rule Q7. Returns (status, bias, reject_reason or None).

    status: "n/a" (below 500 m), "pass", "fail-kept" (Sri Lankan station,
    bias reported), "fail" (analogue, rejected), "not checked" (no normal).
    """
    if elevation < Q7_MIN_ELEVATION_M:
        return "n/a", None, None
    if key not in normals:
        return "not checked", None, None
    bias = round(file_mean - normals[key]["published_mean_c"], 1) + 0.0   # + 0.0: no "-0.0"
    if abs(bias) <= Q7_TOLERANCE_C:
        return "pass", bias, None
    if group == "sri_lanka":
        return "fail-kept", bias, None
    return "fail", bias, (f"Q7: file mean {file_mean:.1f} degC is {bias:+.1f} degC from the "
                          f"published mean {normals[key]['published_mean_c']:.1f} degC")


def screen_one(key: str, entry: dict, epw_dir: Path, stat_dir: Path,
               vintage: str, normals: dict[str, dict] | None = None) -> Screened:
    s = Screened(key=key, entry=entry)
    path = epw_dir / entry["epw_filename"]

    try:                                                       # Q1, Q2
        epw = parse_epw(path)
    except EPWParseError as exc:
        s.reasons.append(f"Q1/Q2: {exc}")
        return s

    limit = int(MAX_SUBSTITUTED_FRACTION * epw.n_hours)        # Q3
    worst_field, worst = "", 0
    for name in epw.missing_counts:
        n = epw.missing_counts[name] + epw.out_of_range_counts.get(name, 0)
        if n > worst:
            worst_field, worst = name, n
    if worst > limit:
        s.reasons.append(f"Q3: {worst} substituted hours in {worst_field} (limit {limit})")

    if epw.period_of_record != vintage:                        # Q4
        s.reasons.append(f"Q4: period of record {epw.period_of_record!r}, set uses {vintage!r}")

    stat = C.read_stat_reference(stat_dir / (Path(entry["epw_filename"]).stem + ".stat"))
    features = C.compute_features(epw, stat.ashrae_zone if stat else "")
    tropical = C.compute_tropical_indices(epw)
    diag = C.compute_diagnostics(epw)

    if not GHI_RANGE_KWH[0] <= features.annual_ghi <= GHI_RANGE_KWH[1]:      # Q5
        s.reasons.append(f"Q5: annual GHI {features.annual_ghi:.0f} kWh/m2 outside {GHI_RANGE_KWH}")
    if not RH_RANGE_PCT[0] <= features.mean_rh <= RH_RANGE_PCT[1]:
        s.reasons.append(f"Q5: mean RH {features.mean_rh:.1f} % outside {RH_RANGE_PCT}")
    if epw.location.wmo.lstrip("0") != str(entry["wmo"]).lstrip("0"):
        s.reasons.append(f"Q5: header WMO {epw.location.wmo}, config {entry['wmo']}")

    if stat is None:                                           # Q6
        s.reasons.append("Q6: .stat file missing or unreadable")
    else:
        for name, ours, theirs in (("HDD18", features.hdd18, stat.hdd18),
                                   ("CDD10", features.cdd10, stat.cdd10)):
            if abs(ours - theirs) > STAT_TOLERANCE:
                s.reasons.append(f"Q6: {name} {ours:.1f} vs EnergyPlus {theirs:.0f}")

    q7_status, q7_bias, q7_reason = q7_check(
        key, entry["group"], diag.elevation, float(epw.dry_bulb.mean()), normals or {})
    if q7_reason:
        s.reasons.append(q7_reason)

    s.values = {**{n: getattr(features, n) for n in C.CONTINUOUS_FEATURES},
                **tropical.as_dict()}
    s.info = {
        "station": epw.location.city, "elevation": diag.elevation,
        "longitude": diag.longitude, "ashrae_zone": features.ashrae_zone,
        "period_of_record": epw.period_of_record, "max_substituted": worst,
        "max_substituted_field": worst_field or "-",
        "dbt_min": diag.dbt_min, "dbt_max": diag.dbt_max,
        "hdd10": diag.hdd10, "cdd18": diag.cdd18,
        "q7_status": q7_status, "q7_bias": "" if q7_bias is None else q7_bias,
        "q7_published_mean": (normals or {}).get(key, {}).get("published_mean_c", ""),
    }
    s.passed = not s.reasons
    return s


def screen_all(config_path: Path = CANDIDATE_CONFIG,
               candidate_dir: Path = CANDIDATE_DIR) -> list[Screened]:
    import yaml
    climates = yaml.safe_load(config_path.read_text())["climates"]
    vintage = common_vintage(candidate_dir / "epw_provenance.json")
    normals = load_normals()
    out = []
    for key, entry in climates.items():
        if entry.get("role") == "excluded":
            continue
        out.append(screen_one(key, entry, candidate_dir / "epw", candidate_dir / "stat",
                              vintage, normals))
    return out


# ---------------------------------------------------------------------------
# Selection helpers (rules S2, S3)
# ---------------------------------------------------------------------------

def matrix(rows: list[Screened]) -> np.ndarray:
    return np.array([[r.values[n] for n in ALL_INDICES] for r in rows], dtype=float)


def envelope_check(rows: list[Screened], training: list[str]) -> list[dict]:
    """S2: each passed Sri Lankan station vs the training [min, max].

    Returns one dict per (station, index) that is OUTSIDE or within
    EDGE_FRACTION of an edge. An empty list means the rule holds cleanly.
    """
    by_key = {r.key: r for r in rows}
    unknown = [k for k in training if k not in by_key or not by_key[k].passed]
    if unknown:
        raise ValueError(f"training keys unknown or failed quality: {unknown}")
    X = matrix([by_key[k] for k in training])
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    issues = []
    for r in rows:
        if not (r.passed and r.entry["group"] == "sri_lanka"):
            continue
        for j, name in enumerate(ALL_INDICES):
            v = r.values[name]
            if v < lo[j] or v > hi[j]:
                out = (lo[j] - v if v < lo[j] else v - hi[j]) / span[j]
                issues.append({"key": r.key, "index": name, "value": v, "status": "OUTSIDE",
                               "detail": f"{100 * out:.1f} % of range beyond [{lo[j]:g}, {hi[j]:g}]"})
            elif v == lo[j] == 0.0:
                continue        # at a physical floor shared with training (e.g. HDD18 = 0): not an edge
            elif min(v - lo[j], hi[j] - v) < EDGE_FRACTION * span[j] and r.key not in training:
                issues.append({"key": r.key, "index": name, "value": v, "status": "near edge",
                               "detail": f"within 5 % of [{lo[j]:g}, {hi[j]:g}]"})
    return issues


def near_duplicates(rows: list[Screened]) -> list[tuple[str, str, float]]:
    """S3: pairs closer than NEAR_DUPLICATE_FRACTION x median pairwise distance.

    Distances on all 12 indices, standardised over the passed candidates.
    """
    passed = [r for r in rows if r.passed]
    X = matrix(passed)
    std = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(std > 0, std, 1.0)
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2))
    iu = np.triu_indices(len(passed), k=1)
    threshold = NEAR_DUPLICATE_FRACTION * float(np.median(D[iu]))
    pairs = [(passed[i].key, passed[j].key, float(D[i, j]))
             for i, j in zip(*iu) if D[i, j] < threshold]
    return sorted(pairs, key=lambda p: p[2])


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

TABLE_COLUMNS = ("key", "city", "country", "group", "eebc_zone", "wmo", "station",
                 "elevation", "ashrae_zone", "period_of_record", "passed", "reasons",
                 "max_substituted", "max_substituted_field", *ALL_INDICES,
                 "dbt_min", "dbt_max", "hdd10", "cdd18",
                 "q7_status", "q7_published_mean", "q7_bias")


def write_table(rows: list[Screened], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(TABLE_COLUMNS)
        for r in rows:
            e = r.entry
            w.writerow([r.key, e["city"], e["country"], e["group"], e["eebc_zone"], e["wmo"],
                        r.info.get("station", ""), r.info.get("elevation", ""),
                        r.info.get("ashrae_zone", ""), r.info.get("period_of_record", ""),
                        "yes" if r.passed else "no", " | ".join(r.reasons),
                        r.info.get("max_substituted", ""), r.info.get("max_substituted_field", ""),
                        *(r.values.get(n, "") for n in ALL_INDICES),
                        *(r.info.get(n, "") for n in ("dbt_min", "dbt_max", "hdd10", "cdd18",
                                                      "q7_status", "q7_published_mean", "q7_bias"))])


def _md_table(header: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_markdown(rows: list[Screened], path: Path, training: list[str] | None) -> None:
    passed = [r for r in rows if r.passed]
    parts = [
        "# Phase 2T.1 screening tables (generated by climate/screen_stations.py)",
        "",
        f"Candidates screened: {len(rows)}; passed: {len(passed)}; rejected: {len(rows) - len(passed)}.",
        "",
        "## Quality",
        "",
        _md_table(["Station", "Group", "Elev. (m)", "ASHRAE", "Max substituted h (field)", "Result"],
                  [[r.key, r.entry["group"], r.info.get("elevation", "-"), r.info.get("ashrae_zone", "-"),
                    f"{r.info.get('max_substituted', '-')} ({r.info.get('max_substituted_field', '-')})",
                    "pass" if r.passed else "REJECT: " + "; ".join(r.reasons)] for r in rows]),
        "",
        "## Q7 reality check (stations at or above 500 m)",
        "",
        _md_table(["Station", "Group", "Elev. (m)", "File mean (degC)", "Published mean (degC)",
                   "Bias (degC)", "Q7"],
                  [[r.key, r.entry["group"], r.info.get("elevation", "-"),
                    f"{r.values['mean_dbt']:.1f}", r.info.get("q7_published_mean", "") or "-",
                    r.info.get("q7_bias", "") if r.info.get("q7_bias", "") != "" else "-",
                    r.info.get("q7_status", "-")]
                   for r in rows if r.info.get("q7_status") not in (None, "n/a")]),
        "",
        "Sources: climate/published_normals.csv.",
        "",
        "## Climate indices (passed stations)",
        "",
    ]
    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    fmt = {"hdd18": "{:.0f}", "cdd10": "{:.0f}", "annual_ghi": "{:.0f}", "mean_dbt": "{:.1f}",
           "mean_rh": "{:.1f}", "latitude": "{:.1f}", "mean_wind": "{:.1f}",
           "mean_dew_point": "{:.1f}", "mean_daily_range": "{:.1f}", "cdh24": "{:.0f}",
           "cdh26": "{:.0f}", "diffuse_fraction": "{:.2f}"}
    parts.append(_md_table(
        ["Station", "Group", *ALL_INDICES],
        [[r.key, r.entry["group"], *(fmt[n].format(r.values[n]) for n in ALL_INDICES)]
         for r in sorted(passed, key=lambda r: (order[r.entry["group"]], r.values["mean_dbt"]))]))

    parts += ["", "## Ranges by group (passed stations)", ""]
    range_rows = []
    for n in ALL_INDICES:
        cells = [n]
        for g in GROUP_ORDER:
            vals = [r.values[n] for r in passed if r.entry["group"] == g]
            cells.append(f"{fmt[n].format(min(vals))} – {fmt[n].format(max(vals))}" if vals else "-")
        range_rows.append(cells)
    parts.append(_md_table(["Index", *(GROUP_LABEL[g] for g in GROUP_ORDER)], range_rows))

    pairs = near_duplicates(rows)
    parts += ["", "## Near-duplicate pairs (rule S3; 12 indices, standardised)", ""]
    parts.append(_md_table(["Station A", "Station B", "Distance"],
                           [[a, b, f"{d:.2f}"] for a, b, d in pairs]) if pairs else "None.")

    if training:
        issues = envelope_check(rows, training)
        parts += ["", f"## Envelope rule S2 for the proposed training set ({len(training)} stations)",
                  "", "Training: " + ", ".join(training), ""]
        parts.append(_md_table(["Station", "Index", "Value", "Status", "Detail"],
                               [[i["key"], i["index"], i["value"], i["status"], i["detail"]]
                                for i in issues]) if issues
                     else "Every Sri Lankan station that passed quality is inside the training range "
                          "on all 12 indices, none within 5 % of an edge.")
    path.write_text("\n".join(parts) + "\n")


def plot_map(rows: list[Screened], path: Path, training: list[str] | None = None) -> None:
    """Two climate planes: temperature-humidity and day-night swing-cloudiness."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    passed = [r for r in rows if r.passed]
    colours = {"Sri Lanka": "#1f6f8b", "Sri Lanka: warm-humid": "#1f6f8b",
               "Sri Lanka: warm-dry": "#d08c2a", "Sri Lanka: mixed": "#5a9e4b",
               "Sri Lanka: upland": "#7b4fa0",
               GROUP_LABEL["regional"]: "#8c8c8c", GROUP_LABEL["highland"]: "#3c3c3c"}
    markers = {"sri_lanka": "o", "regional": "s", "highland": "^"}

    def label(r: Screened) -> str:
        if r.entry["group"] == "sri_lanka":
            return EEBC_LABEL.get(r.entry["eebc_zone"], "Sri Lanka")
        return GROUP_LABEL[r.entry["group"]]

    panels = (("mean_dbt", "mean_dew_point", "Mean air temperature (°C)", "Mean dew point (°C)",
               "Heat and humidity"),
              ("mean_daily_range", "diffuse_fraction", "Mean day–night temperature swing (°C)",
               "Diffuse fraction of sunlight (–)", "Day–night swing and cloudiness"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, (x, y, xl, yl, title) in zip(axes, panels):
        seen = set()
        for r in passed:
            lab = label(r)
            edge = "black" if training and r.key in training else "none"
            ax.scatter(r.values[x], r.values[y], c=colours[lab], marker=markers[r.entry["group"]],
                       s=46, edgecolors=edge, linewidths=1.2,
                       label=None if lab in seen else lab, zorder=3)
            seen.add(lab)
            ax.annotate(r.entry["city"], (r.values[x], r.values[y]), fontsize=6.5,
                        xytext=(3, 3), textcoords="offset points", color="#333333")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if training:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="training"))
        labels.append("proposed training (black outline)")
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), fontsize=8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2T.1 station screen.")
    parser.add_argument("--training", help="comma-separated proposed training keys (rule S2)")
    parser.add_argument("--config", type=Path, default=CANDIDATE_CONFIG)
    parser.add_argument("--candidate-dir", type=Path, default=CANDIDATE_DIR)
    parser.add_argument("--out-dir", type=Path, default=INVENTORY_DIR)
    args = parser.parse_args(argv)

    training = [k.strip() for k in args.training.split(",")] if args.training else None
    rows = screen_all(args.config, args.candidate_dir)

    write_table(rows, args.out_dir / "screening_table.csv")
    write_markdown(rows, args.out_dir / "screening_tables.md", training)
    plot_map(rows, args.out_dir / "figures" / "climate_map.png", training)

    n_pass = sum(r.passed for r in rows)
    print(f"Screened {len(rows)} candidates: {n_pass} passed, {len(rows) - n_pass} rejected")
    for r in rows:
        if not r.passed:
            print(f"   REJECT {r.key}: {'; '.join(r.reasons)}")
    if training:
        issues = envelope_check(rows, training)
        outside = [i for i in issues if i["status"] == "OUTSIDE"]
        print(f"Envelope S2: {len(outside)} outside, {len(issues) - len(outside)} near an edge")
    print(f"Wrote {args.out_dir}/screening_table.csv, screening_tables.md, figures/climate_map.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
