#!/usr/bin/env python3
"""
live_check.py - asks a running tool and compares with direct calls of the optimiser in the same environment (pass marks Q1 to Q3).

    docker run -d --name tool -p 8080:8080 -e QUICK_PER_MINUTE=0 -e SUGGEST_PER_MINUTE=0 office-adviser
    docker cp web/backend/tests/live_check.py tool:/tmp/ && docker exec tool python /tmp/live_check.py

Same answers: 10 buildings with suggestions and 200 random own designs; every field and number, not the texts. 8 of the 10 study cases
can be asked in the tool; the other 2 use research options that it does not offer (free windows, prescriptive path). They are
replaced by a building with fixed choices and a described old office.
Speed and memory are printed; only wrong answers and failures stop the check, because the speed marks are for a rested Mac.
Needs nothing but the packages of the tool.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from optimiser.advise import defaults, suggest
from optimiser.assess import assess, explain
from optimiser.settings import load_study

SHADE = [f"overhang_depth_{k}" for k in "nesw"]


def cases() -> list[dict]:
    study = load_study()
    old = study["building"]
    new = {k: v for k, v in old.items() if k != "orientation"}
    out = [{"site": c["site"], "mode": c["mode"], "building": new if c["mode"] == "new" else old} for c in study["cases"]
           if c["path"] == "ettv" and not c.get("free_windows")]
    out.append({"site": "galle", "mode": "new", "building": {**new, "n_floors": 2}, "locked": {"wall": "brick_225", "orientation": 30, "overhang_depth_n": 0}})
    out.append({"site": "badulla", "mode": "retrofit", "building": {**old, "orientation": 90},
                "existing": {"wall": "hollow_block_200", "glass": "clear_6", "roof_insulation": 1.2, "overhang_depth_s": 0.6}})
    return out


def own_designs(n: int) -> list[dict]:
    d, rng = defaults(), random.Random(52)
    pick = lambda group: rng.choice(d["products"][group])["id"]  # noqa: E731
    out = []
    for i in range(n):
        b = {k: (rng.randint(int(v["min"]), int(v["max"])) if v["whole_number"] else round(rng.uniform(v["min"], v["max"]), 3)) for k, v in d["building_inputs"].items()}
        turn = round(b.pop("orientation"))
        design = {"wall_paint": pick("wall_paints"), "roof_insulation": pick("roof_insulation"), "roof_finish": pick("roof_finishes"), "glass": pick("glass"),
                  **{c: round(rng.uniform(0, 1.5), 2) for c in SHADE}}
        q = {"site": rng.choice(list(d["sites"])), "economics": {"cop": round(rng.uniform(2, 6), 1)}}
        out.append({**q, "mode": "retrofit", "building": {**b, "orientation": turn}, "design": design} if i % 3 == 0 else
                   {**q, "mode": "new", "building": b, "design": {**design, "wall": pick("walls"), "orientation": turn}})
    return out


def direct(q: dict) -> dict:
    kw = {"existing": q.get("existing"), "economics": q.get("economics")}
    if "design" in q:
        a = assess(q["site"], q["building"], q["design"], q["mode"], **kw)
    else:
        a = explain(suggest(q["site"], q["building"], q["mode"], locked=q.get("locked"), **kw), q["site"])
    if q["mode"] == "new":
        del a["asked"]["building"]["orientation"]
    return json.loads(json.dumps(a))


def ask(url: str, q: dict) -> tuple[dict, float]:
    path, t = "assess" if "design" in q else "suggest", time.perf_counter()
    r = urllib.request.Request(f"{url}/api/v1/{path}", json.dumps(q).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=120) as f:
            return json.load(f), time.perf_counter() - t
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path} failed with {e.code}: {e.read().decode()[:500]}\nquestion: {q}") from None


def differences(a, b, where="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in a.keys() | b.keys() if k not in ("messages", "message", "seconds") for x in differences(a.get(k, "-"), b.get(k, "-"), f"{where}.{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b, strict=True)) for x in differences(u, v, f"{where}[{i}]")]
    return [] if a == b else [f"{where}: {a!r} / {b!r}"[:200]]


def memory() -> str:
    """Memory of each Python process of the tool, shared parts counted once (Linux only)."""
    sizes = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if "uvicorn" in (p / "cmdline").read_text() or "spawn_main" in (p / "cmdline").read_text():
                sizes.append(int(next(ln for ln in (p / "smaps_rollup").read_text().splitlines() if ln.startswith("Pss:")).split()[1]) / 1024)
        except OSError:
            pass
    return f"{sum(sizes):.0f} MB in {len(sizes)} processes ({', '.join(f'{s:.0f}' for s in sorted(sizes, reverse=True))})" if sizes else "not available here"


def p95(t: list[float]) -> float:
    return sorted(t)[max(0, -(-95 * len(t) // 100) - 1)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--own", type=int, default=200)
    a = ap.parse_args()
    ask(a.url, own_designs(1)[0])
    print(f"memory at rest:   {memory()}")
    wrong, times = 0, {"own design": [], "suggestion": []}
    questions = {"suggestion": cases(), "own design": own_designs(a.own)}
    for kind, qs in questions.items():
        answers = []
        for q in qs:
            r, s = ask(a.url, q)
            answers.append(r)
            times[kind].append(s)
        print(f"{kind}: {len(qs)} asked, half under {sorted(times[kind])[len(qs) // 2]:.2f} s, 95 % under {p95(times[kind]):.2f} s, slowest {max(times[kind]):.2f} s")
        bad = [(i, d) for i, (q, r) in enumerate(zip(qs, answers, strict=True)) if (d := differences(r, direct(q)))]
        wrong += len(bad)
        print(f"   same as the direct call: {len(qs) - len(bad)} of {len(qs)}")
        for i, d in bad[:3]:
            print(f"   number {i}: {len(d)} differences, e.g. {d[:3]}")
    with ThreadPoolExecutor(5) as pool:
        t = [s for _, s in pool.map(lambda q: ask(a.url, q), questions["suggestion"][:5])]
    print(f"5 suggestions at once: no failure, slowest {max(t):.1f} s")
    print(f"memory after use: {memory()}")
    print("SAME ANSWERS" if not wrong else f"{wrong} ANSWERS DIFFER")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
