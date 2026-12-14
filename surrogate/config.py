"""
config.py - loads surrogate/config.yaml (the frozen Study 2 protocol and gate G-E, 3T.1).

    from surrogate.config import CONFIG, PRIMARY_TARGETS, COOL_STATIONS
    CONFIG["protocol"]["seed"]   # 42
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


CONFIG = load_config()
STUDY: int = CONFIG["study"]
PRIMARY_TARGETS: list[str] = CONFIG["targets"]["primary"]
SECONDARY_TARGETS: list[str] = CONFIG["targets"]["secondary"]
ALL_TARGETS: list[str] = PRIMARY_TARGETS + SECONDARY_TARGETS
SEED: int = CONFIG["protocol"]["seed"]

# Current dataset and S0 reference: the dated `dataset_revision` block (schema 3, 14 Dec 2026)
# supersedes the 3T.1 `dataset_sha256` / `reference_2t7` (kept unchanged in the file as the schema 2 record).
_REV = CONFIG.get("dataset_revision")
DATASET_SCHEMA: int = int(_REV["schema"]) if _REV else 2
DATASET_SHA256: dict[str, str] = dict(_REV["dataset_sha256"] if _REV else CONFIG["dataset_sha256"])
S0_REFERENCE: dict = dict(_REV["reference"] if _REV else CONFIG["reference_2t7"])

# 3T1-D3: station groups by EEBC 2021 climate zone ("cool" = mixed + upland, "warm" = warm-dry + warm-humid)
STATION_GROUPS: dict[str, list[str]] = {g: list(v["stations"]) for g, v in CONFIG["station_groups"].items()
                                        if isinstance(v, dict)}
STATION_GROUP_ZONES: dict[str, list[str]] = {g: list(v["zones"]) for g, v in CONFIG["station_groups"].items()
                                             if isinstance(v, dict)}
COOL_STATIONS: list[str] = STATION_GROUPS["cool"]

# 3T1-D4: stations whose leave-one-station-out fold is an extrapolation (reported separately)
EXTRAPOLATION_STATIONS: list[str] = list(CONFIG["protocol"]["loco"]["extrapolation_stations"])
