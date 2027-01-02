"""
service.py - one checked question in, one answer out. The only place where the web code calls the optimiser.

Runs without a web server, so a test can compare the website's answer with a direct call (pass mark Q1).
No energy, cost or code formula: it turns the sides (compass), calls the optimiser, turns them back and puts messages in plain words.
"""

from __future__ import annotations

from functools import lru_cache

from optimiser import advise
from optimiser.assess import assess, explain
from optimiser.problem import InputError
from optimiser.ranges import ElectricityRange
from optimiser.settings import SettingsError
from surrogate.registry import DesignError
from web.backend.compass import from_model, swap_sides, to_model
from web.backend.questions import Refused
from web.backend.words import plain


def load_models() -> None:
    """Opens the models once and answers one small question, so that the first user does not wait."""
    sur = advise._surrogate()
    ElectricityRange.load()
    sur.predict_values({c: b["min"] for c, b in sur.bounds().to_dict("index").items()}, "colombo")


def _ask(call, question: dict) -> dict:
    q, turned = to_model(question)
    try:
        answer = from_model(call(q), turned)
    except (InputError, SettingsError, DesignError) as e:
        text = swap_sides(str(e)) if turned else str(e)
        raise Refused([{"field": None, "message": plain(text)}]) from None
    if question["mode"] == "new":                                        # its direction stands in the design, not in the building
        del answer["asked"]["building"]["orientation"]
    if "messages" in answer:
        answer["messages"] = [plain(m) for m in answer["messages"]]
    if "message" in answer:
        answer["message"] = plain(answer["message"])
    return answer


def assess_answer(question: dict) -> dict:
    return _ask(lambda q: assess(q["site"], q["building"], q["design"], q["mode"], existing=q["existing"], prices=q["prices"], economics=q["economics"]), question)


def suggest_answer(question: dict, tries: int | None = None) -> dict:
    """`tries` is for tests only; the tool always uses the full search."""
    def call(q: dict) -> dict:
        a = advise.suggest(q["site"], q["building"], q["mode"], existing=q["existing"], locked=q["locked"], prices=q["prices"],
                           economics=q["economics"], tries=tries)
        return explain(a, q["site"])
    return _ask(call, question)


@lru_cache(maxsize=1)
def defaults_answer() -> dict:
    """The defaults of the optimiser; the direction runs to 359 here, because the compass takes care of the rest."""
    d = advise.defaults()
    turn = {**d["building_inputs"]["orientation"], "max": 359, "whole_number": True}
    return {**d, "building_inputs": {**d["building_inputs"], "orientation": turn}}


def model_version() -> dict[str, str]:
    r = advise._surrogate().registry
    return {"built": r["created_utc"][:10], "commit": r["git"]["commit"][:12], **{k: f["sha256"][:12] for k, f in r["files"].items()}}
