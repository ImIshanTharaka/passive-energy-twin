# CoolByDesign

*Passive design adviser for offices in Sri Lanka* — the web tool of this thesis (Phase 5, folder `web/`). Name chosen by Ishan, 2 January 2027.

FastAPI backend (step 5.2), React web pages (5.3), one Docker container. Design documents: [`docs/`](docs/README.md).

## Start it on the Mac

```bash
./venv/bin/python -m pip install -r web/backend/requirements.txt -c surrogate/requirements.txt      # once
./venv/bin/python -m uvicorn web.backend.app:app --port 8000                                        # Ctrl+C stops it
```

Open http://localhost:8000/docs: a page made by FastAPI that lists every question and lets you try it.

With Docker (the official version): `docker build -t coolbydesign .` and `docker run --rm -p 8080:8080 coolbydesign`, then http://localhost:8080/docs.

## Files of `backend/`

| File | Purpose |
|---|---|
| `app.py` | addresses, error messages, start and stop. No calculation |
| `questions.py` | what the browser may send; one plain message per wrong field |
| `answers.py` | the shape of every answer (the contract; the types of the web pages are made from it) |
| `service.py` | one checked question in, one answer out; the only place that calls the optimiser |
| `compass.py` | directions from 0 to 359° |
| `words.py` | names of the code → words of the screen ("overhang on side A") |
| `workers.py` | searches in separate processes; "busy" after a waiting time |
| `limits.py` | size of a question, questions per minute and user |
| `config.py` | settings of the server, from environment variables |
| `container.txt` | exact versions of every package in the container |

| Setting | Default | Meaning |
|---|---|---|
| `SEARCH_WORKERS` | 2 | searches at the same time; about 0.45 GB each |
| `SEARCH_WAIT_S` | 20 | how long a search waits for a free worker before "busy" |
| `SUGGEST_PER_MINUTE`, `QUICK_PER_MINUTE` | 20, 240 | per user; 0 = no limit |
| `BEHIND_PROXY` | 0 | 1 on Cloud Run, where the user's address comes from Google's proxy |

## Tests

```bash
./venv/bin/python web/backend/run_tests.py       # 3 suites: web server, compass, one-way rule
```

GitHub runs them after every push, with the suites of `surrogate/` and `optimiser/`, and also builds the container, compares 210 of its answers
with direct calls (`tests/live_check.py`) and looks for known vulnerabilities (`.github/workflows/tests.yml`).
