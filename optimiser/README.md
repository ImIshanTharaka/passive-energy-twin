# optimiser/ — Phase 4: finding the best office designs (Study 2)

Uses the surrogate backwards: for a site and a building, which real, priced products give the best trade-off between
**electricity** and **construction cost**, within the building code (EEBC 2021)? The recommended design is the one with the
lowest **life-cycle cost** over 20 years. Plan and decisions: `claude/Phase4_Execution_Plan.md` (4-D1…D8).

| File | Purpose |
|---|---|
| `config/catalogue.yaml`, `config/economics.yaml` | prices, product properties, money settings (4.1, locked) |
| `config/study.yaml` | study building, the 10 cases, search settings |
| `settings.py` | reads the two price files; a user's own values replace the defaults for one run |
| `eebc.py` | building-code rules: ETTV, VLT, roof; yes / no for the prescriptive path |
| `cost.py` | electricity, construction cost, life-cycle cost, payback |
| `problem.py` | shopping choice → 23 surrogate inputs → goals and rules; the two reference offices |
| `search.py` | random search, GA, NSGA-II; quality score; runs the study cases |
| `advise.py` | **the call of the web tool** (4.5): site + building + locked items → recommended design, equal choices, trade-offs, savings, code check; `defaults()` |
| `assess.py` | `assess()`: checks one design chosen by the user; `why()` / `explain()`: splits the saving over the changes (5.2) |
| `ranges.py` | the 90 % range of electricity for any COP; `outputs/ranges/range_report.md` (5.2) |
| `config/existing_only.yaml` | products an old office may have but the tool never suggests: clear glass (5.2). Apart from `catalogue.yaml`, whose fingerprint belongs to the official search |
| `check_search.py` | checks the saved search output (pass marks O1 and O2), writes the report and tables of step 4.3 |
| `verify.py` | chooses 5 designs per case by a fixed rule, reads their EnergyPlus runs; pass mark O3, savings, payback (4.4) |
| `what_if.py` | changes one money assumption at a time; pass mark O4 (4.4) |
| `result_figures.py` | the four figures of RQ2 from the saved results (4.4) |
| `tests/`, `run_tests.py` | 10 suites; `tests/by_hand.py` works out rules and costs a second time, separately (pass mark O1) |

```bash
./venv/bin/python -m pip install -r optimiser/requirements.txt -c surrogate/requirements.txt   # once (pymoo)
./venv/bin/python optimiser/run_tests.py            # all tests
./venv/bin/python optimiser/search.py --dev         # short code check, never a result
./venv/bin/python optimiser/search.py               # official run (4.3): committed code, locked prices, default settings
./venv/bin/python optimiser/check_search.py         # after it: O1, O2, outputs/search/search_report.md

# step 4.4, committed code only
./venv/bin/python optimiser/verify.py pick           # chooses the designs, prints the next command
./venv/bin/python simulation/runner/batch_runner.py --samples optimiser/outputs/verify/samples.csv --out optimiser/outputs/verify/runs --workers 8
./venv/bin/python optimiser/verify.py report         # O3 and savings: outputs/verify/verify_report.md
./venv/bin/python optimiser/what_if.py               # O4: outputs/what_if/what_if_report.md
./venv/bin/python optimiser/result_figures.py        # outputs/figures/
```

## The call for the web tool

```python
from optimiser.advise import defaults, suggest

building = {"floor_area": 1660, "aspect_ratio": 1.5, "n_floors": 3, "floor_height": 3.6,      # floor area per storey
            "wwr_north": 0.4, "wwr_east": 0.4, "wwr_south": 0.4, "wwr_west": 0.4}
a = suggest("colombo", building, locked={"wall": "brick_225", "orientation": 0}, economics={"cop": 3.5})
a = suggest("kandy", {**building, "orientation": 90}, mode="retrofit",
            existing={"wall": "hollow_block_200", "roof_insulation": 1.0, "overhang_depth_s": 0.6})
d = defaults()          # prices, money settings, product properties, code limits, input ranges; with source and date
```

`./venv/bin/python optimiser/advise.py [--site kandy] [--mode retrofit] [--json]` prints an example.

| In the answer | Meaning |
|---|---|
| `status` | `ok`, or `no_design` with `message` and `ways_out` (single changes that were tried and work) |
| `recommended` | lowest life-cycle cost |
| `near_equal` | the best design of every other glass within 1 % of that cost: show them as equal choices |
| `trade_offs` | about 60 designs spread along the list, for the chart; `designs_found` = the whole list |
| `comparison` | `before` (typical office, or the existing one in a retrofit) and `code_minimum` |
| `messages` | texts to show: savings are estimates, site warnings, values that were assumed |

- **Existing building** (retrofit): each item is a product id or its properties (`glass`: `glazing_u`, `glazing_shgc`, `vt`; the others may be one
  number, e.g. `roof_insulation: 1.0` is the roof U-value). Items left out are those of the typical office. `glass: "clear_6"` is clear glass (`config/existing_only.yaml`).
- An overhang that is already there stays as it is and costs nothing. New insulation adds to what the roof has; its screed
  buries the old finish, so the roof is coated again.
- **Locks**: products (`keep` in a retrofit), overhang depths, and the orientation of a new building.
- `against_code_minimum` says "about equal" for a win below 2 kWh/m2: 1 for a tie plus up to 1.2 by which the surrogate flattered this win in 4.4.
- Orientation runs from 0 to 180: 200 deg is 20 deg with opposite sides swapped (done for the user by `web/backend/compass.py`).

## Checking an own design, and "why" (5.2)

```python
from optimiser.assess import assess, explain

a = assess("colombo", building, {"wall": "brick_225", "wall_paint": "white", "roof_insulation": "xps_50", "roof_finish": "cool_high",
                                 "glass": "tinted_6", "overhang_depth_n": 1, "overhang_depth_e": 1, "overhang_depth_s": 1,
                                 "overhang_depth_w": 1, "orientation": 0})
b = explain(suggest("colombo", building), "colombo")      # "why" for the recommended design and its equal choices
```

| In the answer of `assess` | Meaning |
|---|---|
| `design`, `comparison`, `messages` | the same numbers and words as in `suggest` |
| `ranges` | 90 % range of electricity and peak cooling; wider at a new site (`range_type`) |
| `code_rules` | every main rule with own value, limit and `ok`. A design that breaks the code is shown, not refused |
| `why` | the saving against the typical (or existing) office, split over wall, paint, roof insulation, roof finish, glass and overhangs. The parts add up to the total. `small`: below 1 kWh/m², within the model's error |

- One design and a batch of designs can differ in the 5th decimal, because the network works with short numbers (float32).

## The parts behind it

```python
from optimiser.problem import DesignProblem
from optimiser.search import search, final_list
from optimiser.settings import Settings, load_study
from surrogate.registry import Surrogate

p = DesignProblem(Surrogate.load(), "colombo", load_study()["building"], mode="new",
                  settings=Settings.load(economics={"cop": 3.5}))        # leave out `settings` for the defaults
table = final_list(p, search(p).X)                                       # one design is marked `recommended`
```

## Rules worth knowing
- Savings in the thesis come from EnergyPlus (`verify.py`), not from the surrogate. The comparison offices face the same way as the
  recommended design.
- All costs are per m² of total floor and count only what differs between designs; a retrofit counts only what is bought.
- A retrofit starts from the typical office of `catalogue.yaml`, unless `existing` says otherwise. Items can be kept as they are;
  a bare dark roof cannot, because it breaks the roof rules. It gets no credit for a smaller AC plant (`ac_plant.count_in_retrofit`).
- Façade inputs are building-relative. In a building turned by 180° the "north" façade looks south: use `faces_n` … `faces_w`.
- Kandy lies in a district listed under both warm zones; the stricter glass limit (SHGC 0.22) is used.
- ETTV: glass SC = SHGC / 0.87; tables interpolated between directions and overhang ratios; side fins ignored (stricter).
- Overhangs are as wide as the window and shade the same window height as in the EnergyPlus model.
