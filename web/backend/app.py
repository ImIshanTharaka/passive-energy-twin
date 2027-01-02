#!/usr/bin/env python3
"""
app.py - the web server of the tool (FastAPI). Thin on purpose: it checks the question, calls service.py and sends the answer.

    ./venv/bin/python -m uvicorn web.backend.app:app --port 8000        # then open http://localhost:8000/docs

Starts only when the models fit their SHA-256 fingerprints (ADR-5). Stores nothing (ADR-3) and logs no inputs.
Every error has the same shape: {"errors": [{"field": "building.floor_area", "message": "..."}]}.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from web.backend import service
from web.backend.answers import AssessAnswer, Defaults, Health, Problem, SuggestAnswer
from web.backend.config import NAME, TAGLINE, Config
from web.backend.limits import BodyLimit, RateLimit, TooMany
from web.backend.questions import AssessQuestion, Refused, SuggestQuestion, check
from web.backend.words import word
from web.backend.workers import Busy, SearchWorkers

log = logging.getLogger("web.backend")
REFUSALS = {413: "the question is too large", 422: "a value is not allowed; the answer names the field", 429: "too many questions from one user"}


def _problem(status: int, errors: list[dict], headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"errors": errors}, status, headers)


def _readable(e: dict) -> dict:
    """One message of pydantic in plain words."""
    loc = [str(p) for p in e["loc"][1:]]
    if loc[:1] == ["existing"]:                                          # the alternatives of an item ("product or value") are one field
        loc = loc[:2]
    field, name = ".".join(loc)[:80] or None, word(loc[-1]) if loc else "question"
    if e["type"] == "json_invalid":
        return {"field": None, "message": "The question is not valid JSON."}
    text = {"missing": f"please give the {name}", "extra_forbidden": "this field is not known", "literal_error": f"{name}: this choice is not known"}.get(
        e["type"], f"{name}: this value has the wrong form")
    if e["type"] in ("float_type", "float_parsing", "finite_number"):
        text = f"{name} must be a number"
    return {"field": field, "message": text[:1].upper() + text[1:]}


def create_app(config: Config | None = None, workers: SearchWorkers | None = None) -> FastAPI:
    """`workers` is for tests, which use a short search."""
    cfg = config or Config.from_env()

    @asynccontextmanager
    async def life(app: FastAPI):
        service.load_models()
        app.state.search = workers or SearchWorkers(cfg.search_workers, cfg.search_wait_s)
        await app.state.search.start()
        log.warning("ready: model %s, %d search worker(s)", service.model_version(), app.state.search.workers)
        yield
        app.state.search.stop()

    app = FastAPI(title=NAME, summary=TAGLINE, version="1", lifespan=life,
                  description="Estimates for the early design of air-conditioned offices. Not an official approval.")
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(BodyLimit, max_bytes=cfg.max_body_bytes)
    quick, slow = RateLimit(cfg.quick_per_minute, cfg.behind_proxy), RateLimit(cfg.suggest_per_minute, cfg.behind_proxy)
    refusals = {k: {"model": Problem, "description": v} for k, v in REFUSALS.items()}

    @app.get("/health", response_model=Health, tags=["server"])
    async def health():
        """Is the tool running, and with which model?"""
        return {"status": "ok", "model": service.model_version(), "search_workers": app.state.search.workers}

    @app.get("/api/v1/defaults", response_model=Defaults, response_model_exclude_unset=True, tags=["tool"], dependencies=[Depends(quick)])
    def defaults():
        """Products, prices, money settings, code limits, input ranges and sites."""
        return service.defaults_answer()

    @app.post("/api/v1/assess", response_model=AssessAnswer, response_model_exclude_unset=True, responses=refusals, tags=["tool"], dependencies=[Depends(quick)])
    def assess(question: AssessQuestion):
        """Checks one design: energy with range, costs, building code, and why it saves electricity."""
        return service.assess_answer(check(question))

    @app.post("/api/v1/suggest", response_model=SuggestAnswer, response_model_exclude_unset=True, tags=["tool"], dependencies=[Depends(slow)],
              responses={**refusals, 503: {"model": Problem, "description": "all search workers are busy"}})
    async def suggest(question: SuggestQuestion):
        """Searches good designs; takes some seconds. `no_design` is a normal answer: nothing obeys the building code, with ways out."""
        return await app.state.search.run(await run_in_threadpool(check, question))

    @app.exception_handler(Refused)
    async def refused(_: Request, e: Refused):
        return _problem(422, e.errors)

    @app.exception_handler(RequestValidationError)
    async def wrong_shape(_: Request, e: RequestValidationError):
        errors = [_readable(x) for x in e.errors()[:20]]
        return _problem(422, [x for i, x in enumerate(errors) if x["field"] not in {y["field"] for y in errors[:i]}])

    @app.exception_handler(TooMany)
    async def too_many(_: Request, e: TooMany):
        return _problem(429, [{"field": None, "message": f"Too many questions in a short time. Please try again in {e.seconds} seconds."}], {"Retry-After": str(e.seconds)})

    @app.exception_handler(Busy)
    async def busy(_: Request, e: Busy):
        return _problem(503, [{"field": None, "message": "The tool is busy. Your inputs are kept; please try again in a moment."}], {"Retry-After": "5"})

    @app.exception_handler(HTTPException)
    async def not_found(_: Request, e: HTTPException):
        return _problem(e.status_code, [{"field": None, "message": str(e.detail)}], getattr(e, "headers", None))

    @app.exception_handler(Exception)
    async def our_fault(_: Request, e: Exception):                       # the details stay in the server log
        return _problem(500, [{"field": None, "message": "Sorry, something went wrong on our side. Your inputs are kept; please try again."}])

    return app


app = create_app()
