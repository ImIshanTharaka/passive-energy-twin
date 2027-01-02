"""config.py - the few settings of the server, each from an environment variable (used by Docker and Cloud Run)."""

from __future__ import annotations

import os
from dataclasses import dataclass

NAME = "CoolByDesign"
TAGLINE = "Passive design adviser for offices in Sri Lanka"


@dataclass(frozen=True)
class Config:
    search_workers: int = 2              # processes that search; each holds its own copy of the models (ADR-2)
    search_wait_s: float = 20.0          # a search waits this long for a free worker, then the answer is "busy"
    suggest_per_minute: int = 20         # per user; 0 = no limit
    quick_per_minute: int = 240          # own design and defaults; the own-design tab asks again after every change
    behind_proxy: bool = False           # True on Cloud Run: the user's address is the last one in X-Forwarded-For
    max_body_bytes: int = 64 * 1024      # a question is about 1 kB

    @classmethod
    def from_env(cls) -> "Config":
        d = cls()
        get = os.environ.get
        return cls(search_workers=int(get("SEARCH_WORKERS", d.search_workers)), search_wait_s=float(get("SEARCH_WAIT_S", d.search_wait_s)),
                   suggest_per_minute=int(get("SUGGEST_PER_MINUTE", d.suggest_per_minute)), quick_per_minute=int(get("QUICK_PER_MINUTE", d.quick_per_minute)),
                   behind_proxy=get("BEHIND_PROXY", "0") == "1", max_body_bytes=int(get("MAX_BODY_BYTES", d.max_body_bytes)))
