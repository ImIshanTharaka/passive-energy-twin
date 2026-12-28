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
| `check_search.py` | checks the saved search output (pass marks O1 and O2), writes the report and tables of step 4.3 |
| `verify.py` | chooses 5 designs per case by a fixed rule, reads their EnergyPlus runs; pass mark O3, savings, payback (4.4) |
| `what_if.py` | changes one money assumption at a time; pass mark O4 (4.4) |
| `result_figures.py` | the four figures of RQ2 from the saved results (4.4) |
| `tests/`, `run_tests.py` | 7 suites; `tests/by_hand.py` works out rules and costs a second time, separately (pass mark O1) |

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
- A retrofit starts from the typical office of `catalogue.yaml`. Paint and glass can also be kept as they are; the bare
  dark roof cannot, because it breaks the roof rules. It gets no credit for a smaller AC plant (`ac_plant.count_in_retrofit`).
- Façade inputs are building-relative. In a building turned by 180° the "north" façade looks south: use `faces_n` … `faces_w`.
- Kandy lies in a district listed under both warm zones; the stricter glass limit (SHGC 0.22) is used.
- ETTV: glass SC = SHGC / 0.87; tables interpolated between directions and overhang ratios; side fins ignored (stricter).
- Overhangs are as wide as the window and shade the same window height as in the EnergyPlus model.
