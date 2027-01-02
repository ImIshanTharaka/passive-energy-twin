# Architecture

**Main idea:** one program (the backend) in one Docker container serves the web pages and answers their questions. It calls the code of Phases 3 and 4 and contains no energy or cost formula of its own.

The maps follow the C4 model (Simon Brown, [c4model.com](https://c4model.com/)), which shows a system at several zoom levels. In C4 a "container" is any part that runs by itself, not only a Docker container.

## 1. Who uses it: system context

![System context diagram](diagrams/1_context.png)

EnergyPlus and model training stay on the researcher's computer. The tool only receives the finished model files.

## 2. What runs: containers

![Container diagram](diagrams/2_containers.png)

- **Web pages** run in the user's browser and hold all the inputs. The server remembers nothing between two questions ([ADR-3](decisions/ADR-3_no_database.md)).
- **Backend** answers the quick questions itself: defaults, own design, site check.
- **Search workers** are separate processes, so that a search of several seconds does not block the quick questions ([ADR-2](decisions/ADR-2_search_inside_the_request.md)).

## 3. What is inside: components

![Component diagram](diagrams/3_components.png)

| Folder | New in Phase 5 | Rule |
|---|---|---|
| `web/backend/` | routes, request checks, compass (`compass.py`), search runner, site upload, PDF report | May use `optimiser` and `surrogate`. No formulas |
| `web/frontend/` | pages | Talks only to the API |
| `optimiser/` | `assess.py` (own design and "why"), `ranges.py` (range of electricity), `config/existing_only.yaml` (clear glass) | Search, cost and rule code stays as it is, so Phase 4 results stay valid |
| `surrogate/`, `simulation/` | nothing | Never import from `web` or `optimiser` |

## 4. What happens after "Get suggestions"

![Sequence diagram](diagrams/4_suggest_sequence.png)

20,000 designs are scored in about 200 rounds of 100. The 64 mixes for "why" are needed once for each design shown with its reasons.

## 5. The API (the exact contract is at `/docs` and `/openapi.json` of the running tool)

| Address | Sent | Returned |
|---|---|---|
| `GET /api/v1/defaults` | – | lists, prices, money settings, code limits, input ranges, sites |
| `POST /api/v1/assess` | site, mode, building, existing, design, prices, settings | energy with ranges, costs, code check, comparison offices, why, messages |
| `POST /api/v1/suggest` | site, mode, building, existing, locked, prices, settings | the answer of `suggest` plus "why" for the recommended and equal designs |
| `POST /api/v1/report` (extra) | the inputs of one design | PDF |
| `POST /api/v1/site` (extra) | EPW file | name, country, 4 climate values, warnings |
| `GET /health` | – | running or not, model version |

| Code | Meaning | On the screen |
|---|---|---|
| 200 | answer; also "no design obeys the code", which is a real answer with ways out | results or ways out |
| 413 | the upload is too large | message at the upload |
| 422 | a value is not allowed; the answer names the field | message beside the field |
| 429 | too many requests from one user | wait and try again |
| 503 | all search workers stayed busy | inputs kept, try again |
| 500 | our fault; details only in the server log | short apology, inputs kept |

## 6. Rules found while drawing this

Checked against the code at `e265f5b`.

1. **Sides are called A, B, C, D.** In the code "north" means the side that faces north *before* the building is turned. The search often turns a building by 180°, and then "north" faces south. The screen uses letters plus the true direction. A = `north`, B = `east`, C = `south`, D = `west`.
2. **Compass rule.** The model accepts 0 to 180°. For a larger angle the backend subtracts 180° and swaps A with C and B with D, for windows, overhangs and locks. It swaps them back in the answer. Example: side A faces 200° → 20°, sides swapped.
3. **Own site without storage.** `/site` returns the 4 climate values, the browser keeps them and sends them with every later question. The backend checks them again, because a browser can send anything.
4. **"Let the tool choose" has no meaning for an own design.** The own-design tab has its own direction field, filled from the form or from the suggested design.
5. **Answer size.** One suggestion is about 142 kB, mostly the 60 or so designs of the chart. It is compressed when sent.
6. **Likely range of electricity** (added in 5.2, `optimiser/ranges.py`). The model has ranges for cooling, total energy, peak cooling and lighting, but not for electricity (= total energy − cooling + cooling ÷ COP), which now has its own.
7. **Memory** (measured in 5.2 in the container, limit 2 GB). Backend + 1 worker about 0.9 to 1.0 GB, backend + 2 workers about 1.2 to 1.4 GB. The processes share the files of the libraries, which the first estimate (720 to 840 MB each) counted several times.

## 7. Points for step 5.2

All four proposals agreed by Ishan, 1 January 2027. All done in 5.2. Workers: 2 fit in 2 GB, so 2 are used online too (setting `SEARCH_WORKERS`; agreed by Ishan, 2 January 2027). Waiting time: 20 s.

| Point | Proposal | Evidence so far |
|---|---|---|
| Range of electricity | Use the method of step 3T.5 on electricity itself, from the saved predictions. No new simulation or training. Make it depend on the COP the user types | 4,000 saved predictions, COP 3: known station ± 0.99 kWh/m², new site ± 2.50 (Nuwara Eliya left out, as in 3T.5). On the unseen test designs ± 0.99 covered 93.5 % of 200. The shortcut "cooling range ÷ COP" covers only 88 % at COP 3 and 73 % at COP 10 |
| Workers and memory online | Number of workers is a setting: 1 on Cloud Run with 2 GB, 2 or more on the Mac. Measure in the real container before choosing | §6, rule 7 |
| Waiting time before "busy" | About 20 s, then 503 | Five searches one after another: about 12 s on the Mac (2.3 s each), about 28 s on a 2-core cloud computer (5.5 s each) |
| "Why" in a retrofit | Same split without the wall, which a retrofit keeps | `suggest` never changes the wall in a retrofit |
