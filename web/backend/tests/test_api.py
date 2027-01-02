"""test_api.py - the web server: answers, refusals in plain words, limits, busy workers (step 5.2).
Run:  ./venv/bin/python web/backend/tests/test_api.py"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "optimiser" / "tests"))
from common import raises, run                                          # noqa: E402
from fastapi.testclient import TestClient                               # noqa: E402

from optimiser import advise                                            # noqa: E402
from optimiser.assess import assess, explain                            # noqa: E402
from web.backend.app import create_app                                  # noqa: E402
from web.backend.config import Config                                   # noqa: E402
from web.backend.limits import RateLimit, TooMany                       # noqa: E402
from web.backend.questions import AssessQuestion, Refused, SuggestQuestion, check    # noqa: E402
from web.backend.service import suggest_answer                          # noqa: E402
from web.backend.words import WORDS, plain                              # noqa: E402
from web.backend.workers import Busy, SearchWorkers                     # noqa: E402

B = {"floor_area": 1660, "aspect_ratio": 1.5, "n_floors": 3, "floor_height": 3.6, "wwr_north": 0.4, "wwr_east": 0.4, "wwr_south": 0.4, "wwr_west": 0.4}
SHADE = {f"overhang_depth_{k}": 1.0 for k in "nesw"}
D = {"wall": "brick_225", "wall_paint": "white", "roof_insulation": "xps_50", "roof_finish": "cool_high", "glass": "tinted_6", **SHADE, "orientation": 0}
KEEP = {**dict.fromkeys(("wall_paint", "roof_insulation", "roof_finish", "glass"), "keep"), **dict.fromkeys(SHADE, 0)}
OWN = {"site": "colombo", "building": B, "design": D}
OLD = {"site": "kandy", "mode": "retrofit", "building": {**B, "orientation": 90}, "design": KEEP}
FIND = {"site": "colombo", "building": B}
QUICK = partial(suggest_answer, tries=2000)
OPEN = Config(search_workers=1, suggest_per_minute=0, quick_per_minute=0)
api: TestClient


def post(path: str, question, client: TestClient | None = None):
    r = (client or api).post(f"/api/v1/{path}", json=question)
    return r.status_code, r.json()


def refused(question: dict, path: str = "assess") -> dict[str, str]:
    """{field: message} of a refusal."""
    code, a = post(path, question)
    assert code == 422 and list(a) == ["errors"] and a["errors"], (code, str(a)[:300])
    return {e["field"]: e["message"] for e in a["errors"]}


def change(question: dict, **parts) -> dict:
    """A copy with values changed: change(OWN, building={"n_floors": 9})."""
    q = copy.deepcopy(question)
    for k, v in parts.items():
        q[k] = {**q.get(k, {}), **v} if isinstance(v, dict) else v
    return q


def check_health_and_defaults():
    about = api.get("/openapi.json").json()["info"]
    assert (about["title"], about["summary"]) == ("CoolByDesign", "Passive design adviser for offices in Sri Lanka")
    h = api.get("/health").json()
    assert h["status"] == "ok" and h["search_workers"] == 1 and set(h["model"]) == {"built", "commit", "network", "peak"}
    d, own = api.get("/api/v1/defaults").json(), json.loads(json.dumps(advise.defaults()))
    assert d["building_inputs"].pop("orientation")["max"] == 359 and own["building_inputs"].pop("orientation")["max"] == 180
    assert d == own, "nothing of the optimiser's defaults is lost or changed"


def check_own_design_is_the_optimisers_answer():
    """Every field and number of the direct call; only the messages are in other words."""
    for q in (OWN, OLD, change(OWN, economics={"cop": 4}, prices={"glass.tinted_6": 9000}, site="badulla"),
              change(OLD, existing={"glass": "clear_6", "roof_insulation": 1.2, "overhang_depth_e": 0.5, "wall": {"wall_u_value": 2, "wall_thermal_mass": 200}},
                     design={"glass": "solar_lowe_6", "overhang_depth_e": 0.5})):
        code, a = post("assess", q)
        assert code == 200, a
        direct = json.loads(json.dumps(assess(q["site"], q["building"], q["design"], q.get("mode", "new"), existing=q.get("existing"),
                                              prices=q.get("prices"), economics=q.get("economics"))))
        if q.get("mode") != "retrofit":
            del direct["asked"]["building"]["orientation"]
        assert len(a.pop("messages")) == len(direct.pop("messages")) and a == direct


def check_suggestions_are_the_optimisers_answer():
    for q in (FIND, change(FIND, site="nuwara_eliya", locked={"glass": "coated_blue_6", "orientation": 30})):
        code, a = post("suggest", q)
        direct = json.loads(json.dumps(explain(advise.suggest(q["site"], q["building"], locked=q.get("locked"), tries=2000), q["site"])))
        del direct["asked"]["building"]["orientation"]
        for x in (a, direct):
            x.pop("seconds"), x.pop("messages")
        assert code == 200 and a == direct
        assert all("why" in d for d in [a["recommended"], *a["near_equal"]]) and "why" not in a["trade_offs"][0]


def check_any_direction():
    turned = change(OWN, design={"orientation": 200, "overhang_depth_n": 0.3}, building={"wwr_east": 0.2})
    code, a = post("assess", turned)
    assert code == 200 and a["design"]["orientation_deg"] == 200 and a["design"]["faces"]["n"] == "S"
    assert a["design"]["overhang_depth_m"]["n"] == 0.3 and a["design"]["window_ratio"]["east"] == 0.2 and a["asked"]["building"]["wwr_east"] == 0.2


def check_no_design_is_an_answer_in_plain_words():
    none = dict.fromkeys(SHADE, 0)
    code, a = post("suggest", change(FIND, locked={**none, "overhang_depth_n": 0.1, "glass": "tinted_6", "orientation": 190}))
    assert code == 200 and a["status"] == "no_design" and {"change": "release", "item": "glass"} in a["ways_out"]
    assert "lock on glass" in a["message"] and "_" not in a["message"], a["message"]


def check_messages_have_no_code_names():
    for path, q in (("assess", OWN), ("assess", OLD), ("suggest", FIND)):
        for m in post(path, q)[1]["messages"]:
            assert "_" not in m and "`" not in m, m
    assert plain("locked overhang_depth_n: the building already has 'xps_25' there") == "Overhang on side A: the building already has 25 mm XPS there"


def check_wrong_values_name_the_field():
    f = refused(change(OWN, site="london", building={"n_floors": 9, "wwr_east": 0.95}, design={"glass": "gold", "orientation": 360}))
    assert set(f) == {"site", "building.n_floors", "building.wwr_east", "design.glass", "design.orientation"}, f
    assert f["building.n_floors"] == "Number of storeys must be a whole number from 1 to 5" and f["building.wwr_east"] == "Windows on side B must be from 10% to 80%", f
    cases = [
        (change(OWN, building={"n_floors": 2.5}), "building.n_floors"), (change(OWN, building={"floor_area": "big"}), "building.floor_area"),
        (change(OWN, building={"floor_area": "1660"}), "building.floor_area"), (change(OWN, building={"floor_area": True}), "building.floor_area"),
        (change(OWN, building={"floor_area": None}), "building.floor_area"), (change(OWN, building={"colour": 1}), "building.colour"),
        (change(OWN, building={"orientation": 10}), "building.orientation"), (change(OWN, existing={"wall": "brick_225"}), "existing"),
        (change(OWN, design={"glass": None}), "design.glass"), (change(OWN, design={"wall": "keep"}), "design.wall"), (change(OWN, design={"orientation": None}), "design.orientation"),
        (change(OWN, design={"glass": "clear_6"}), "design.glass"), (change(OWN, design={"orientation": 10.5}), "design.orientation"),
        (change(OWN, mode="other"), "mode"), (change(OWN, prices={"gold": 1}), "prices.gold"), (change(OWN, prices={"glass.tinted_6": -1}), "prices.glass.tinted_6"),
        (change(OWN, economics={"cop": 50}), "economics.cop"), (change(OWN, economics={"period_years": 2.5}), "economics.period_years"),
        (change(OWN, economics={"metadata": 1}), "economics.metadata"), (change(OWN, extra=1), "extra"),
        (change(OLD, building={"orientation": None}), "building.orientation"), (change(OLD, design={"wall": "brick_225"}), "design.wall"),
        (change(OLD, design={"orientation": 5}), "design.orientation"), (change(OLD, design={"roof_insulation": "xps_25"}), "design.roof_finish"),
        (change(OLD, existing={"overhang_depth_s": 0.5}, design={"overhang_depth_s": 1.0}), "design.overhang_depth_s"),
        (change(OLD, existing={"glass": "clear_6"}, design={"glass": "neutral50_on_tinted"}), "design.glass"), (change(OLD, existing={"glass": "gold"}), "existing.glass"),
        (change(OLD, existing={"glass": {"glazing_u": 5}}), "existing.glass"), (change(OLD, existing={"glass": {"glazing_u": 5, "glazing_shgc": 0.3, "vt": 1}}), "existing.glass.vt"),
        (change(OLD, existing={"wall": 2.5}), "existing.wall"), (change(OLD, existing={"roof_insulation": 9}), "existing.roof_insulation"),
        (change(OLD, existing={"wall": {"wall_u_value": 99, "wall_thermal_mass": 200}}), "existing.wall.wall_u_value")]
    for q, field in cases:
        f = refused(q)
        assert set(f) == {field} and f[field][0].isupper() and "_" not in f[field], (field, f)
    assert set(refused(change(FIND, locked={"glass": "gold"}), "suggest")) == {"locked.glass"}
    f = refused(change(OLD, design=None, locked={"roof_finish": "keep", "roof_insulation": "xps_25"}) | {"design": None}, "suggest")
    assert set(f) == {"design"}, "a field of the other question is refused"


def check_refusals_of_the_optimiser_are_plain():
    q = {k: v for k, v in OLD.items() if k != "design"}
    f = refused(change(q, locked={"roof_finish": "keep", "roof_insulation": "xps_25"}), "suggest")
    assert list(f) == [None] and "_" not in f[None] and "'" not in f[None], f


def check_not_json_and_unknown_address():
    for body in (b"", b"{", b"[]", b"null", b"\xff\xfe", b'{"site": NaN}', b"[" * 5000):
        r = api.post("/api/v1/assess", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 422 and r.json()["errors"], (body[:20], r.status_code)
    r = api.post("/api/v1/assess", content=json.dumps(change(OWN, building={"floor_area": float("nan")})).encode(), headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert api.get("/nothing").status_code == 404 and api.get("/api/v1/assess").status_code == 405 and "errors" in api.get("/nothing").json()


def check_nonsense_never_crashes():
    """600 questions with one to three random changes, half of them sensible: a good answer or a clear refusal, never an error of ours."""
    rng = random.Random(3)
    bounds = api.get("/api/v1/defaults").json()["building_inputs"]
    sensible = {**{k: [v["min"], v["max"]] for k, v in bounds.items()}, **{k: [0, 0.01, 0.5, 1.5] for k in SHADE}, "wall": ["hollow_block_150"], "wall_paint": ["light", "keep"],
                "roof_insulation": ["xps_25", "keep"], "roof_finish": ["cool_standard", "keep"], "glass": ["dgu_solar", "clear_6", "keep"], "cop": [1, 10], "period_years": [1, 60],
                "site": ["mannar"], "mode": ["new", "retrofit"], "existing": [None], "prices": [{}]}
    values = [None, "", "keep", "brick_225", "clear_6", "xps_100", "neutral50_on_tinted", "é☃" * 20, "x" * 500, -1, 0, 0.0, 1e-9, 0.015, 0.3, 1, 1.5, 2, 5, 90, 180, 181, 359,
              1e308, -1e308, 10**30, True, [], [1], {}, {"vt": 1}, {"glazing_u": 5.8, "glazing_shgc": 0, "vt": 0.5}, {"glazing_u": 5.8, "glazing_shgc": 0.82, "vt": 0.89}]
    fields = {"building": [*B, "orientation", "infiltration_q75", "sidefin_depth"], "design": list(D), "existing": [k for k in D if k != "orientation"],
              "economics": ["cop", "period_years", "real_discount_rate", "maintenance.wall_repaint_interval_years", "electricity.power_factor"],
              "prices": ["glass.tinted_6", "window_frame", "overhang.retrofit"], "": ["site", "mode", "building", "design", "existing", "prices"]}
    count = {200: 0, 422: 0}
    for i in range(600):
        q = copy.deepcopy(rng.choice([OWN, OLD]))
        for _ in range(rng.randint(1, 3)):
            part = rng.choice(list(fields))
            k = rng.choice(fields[part])
            v = rng.choice(sensible[k] if k in sensible and rng.random() < 0.6 else values)
            if part == "":
                q[k] = v
            elif isinstance(q.setdefault(part, {}), dict):
                q[part][k] = v
        code, a = post("assess", q)
        assert code in count, (i, code, a, q)
        count[code] += 1
        assert code == 200 or all(e["message"] for e in a["errors"])
    assert count[200] > 60 and count[422] > 200, count


def check_extreme_buildings_are_answered():
    """All corners of the allowed ranges: numbers in the answer stay finite and the parts of "why" add up."""
    bounds, rng = api.get("/api/v1/defaults").json()["building_inputs"], random.Random(4)
    for _ in range(40):
        b = {k: rng.choice([v["min"], v["max"]]) for k, v in bounds.items() if k != "orientation"}
        code, a = post("assess", change(OWN, building=b, design={"orientation": rng.choice([0, 90, 180, 181, 359])}, site=rng.choice(["jaffna", "nuwara_eliya", "mannar"])))
        assert code == 200, (b, a)
        w = a["why"]
        assert math.isclose(sum(p["saves_kwh_m2"] for p in w["parts"]), w["saves_kwh_m2"], abs_tol=1e-3)
        assert a["ranges"]["electricity_kwh_m2"]["low"] > 0


def check_too_large_and_too_many():
    with TestClient(create_app(Config(search_workers=1, suggest_per_minute=2, quick_per_minute=3), SearchWorkers(1, 5, search=QUICK))) as c:
        r = c.post("/api/v1/assess", content=b" " * 70_000, headers={"content-type": "application/json"})
        assert r.status_code == 413 and r.json()["errors"]
        codes = [post("assess", OWN, c)[0] for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429], codes
        r = c.post("/api/v1/assess", json=OWN)
        assert 1 <= int(r.headers["retry-after"]) <= 61 and "try again" in r.json()["errors"][0]["message"]
        assert [post("suggest", FIND, c)[0] for _ in range(3)] == [200, 200, 429], "searches are counted separately"
        assert c.get("/health").status_code == 200, "the health page is never limited"


def check_limit_counts_each_user():
    class Req:
        def __init__(self, listed, host="10.0.0.1"):
            self.headers = type("H", (), {"getlist": lambda _, k: [listed] if listed else []})()
            self.client = type("C", (), {"host": host})()
    now = [0.0]
    limit = RateLimit(2, True, clock=lambda: now[0])
    ask = lambda listed: asyncio.run(limit(Req(listed)))  # noqa: E731
    ask("1.1.1.1"), ask("9.9.9.9, 1.1.1.1")
    assert raises(TooMany, lambda: ask("7.7.7.7, 1.1.1.1")) == "61", "an invented first address does not help"
    ask("2.2.2.2")
    now[0] = 60.0
    ask("1.1.1.1")
    assert RateLimit(1, False).user(Req("1.1.1.1")) == "10.0.0.1", "without a proxy the header is not believed"


def slow_search(question: dict) -> dict:
    time.sleep(question["s"])
    return question


def dying_search(question: dict) -> dict:
    if question["die"]:
        os._exit(1)
    return question


def nothing() -> None:
    pass


def check_busy_and_broken_workers():
    async def queue():
        w = SearchWorkers(2, wait_s=0.5, search=slow_search, prepare=nothing)
        await w.start()
        t = time.time()
        res = await asyncio.gather(*(w.run({"s": 1.2}) for _ in range(5)), return_exceptions=True)
        assert sum(isinstance(r, Busy) for r in res) == 3 and time.time() - t < 3, res
        assert await w.run({"s": 0}) == {"s": 0}, "free again"
        w.stop()

    async def broken():
        w = SearchWorkers(1, wait_s=5, search=dying_search, prepare=nothing)
        await w.start()
        res = await asyncio.gather(w.run({"die": True}), return_exceptions=True)
        assert isinstance(res[0], Busy) and await w.run({"die": False}) == {"die": False}, "a new worker takes over"
        w.stop()
    asyncio.run(queue()), asyncio.run(broken())


def no_models() -> None:
    raise RuntimeError("model file changed")


def check_does_not_start_without_its_models():
    async def start():
        w = SearchWorkers(1, 1, prepare=no_models)
        try:
            await w.start()
        finally:
            w.stop()
    raises(Exception, lambda: asyncio.run(start()))


def check_our_own_error_shows_no_details():
    from web.backend import service
    original = service.assess_answer
    service.assess_answer = lambda q: 1 / 0
    try:
        r = TestClient(api.app, raise_server_exceptions=False).post("/api/v1/assess", json=OWN)
    finally:
        service.assess_answer = original
    assert r.status_code == 500 and "division" not in r.text and "errors" in r.json()


def check_every_field_has_a_word():
    for model, part, q in ((AssessQuestion, "design", OWN), (SuggestQuestion, "locked", FIND)):
        assert check(model(**q))["site"] == "colombo"
        for name in model.model_fields[part].annotation.model_fields if part == "design" else D:
            assert name in WORDS, name
    raises(Refused, lambda: check(AssessQuestion(**change(OWN, site="x"))))


if __name__ == "__main__":
    with TestClient(create_app(OPEN, SearchWorkers(1, 20, search=QUICK))) as api:
        run("WEB SERVER", [check_health_and_defaults, check_own_design_is_the_optimisers_answer, check_suggestions_are_the_optimisers_answer, check_any_direction,
                           check_no_design_is_an_answer_in_plain_words, check_messages_have_no_code_names, check_wrong_values_name_the_field,
                           check_refusals_of_the_optimiser_are_plain, check_not_json_and_unknown_address, check_nonsense_never_crashes, check_extreme_buildings_are_answered,
                           check_too_large_and_too_many, check_limit_counts_each_user, check_busy_and_broken_workers, check_does_not_start_without_its_models,
                           check_our_own_error_shows_no_details, check_every_field_has_a_word])
