# Web-Based Digital Twin Framework for Passive Building Energy Optimisation

MSc Computer Science research, University of Moratuwa — M.G.I. Tharaka (Ishan), supervised by Prof. Indika Perera.

One folder per framework component (Phase 3 plan, decision P-L1). Dependencies point one way only:
`simulation` <- `surrogate` <- `optimiser` <- `web` (P-L3).

| Folder | Phase | Status |
|---|---|---|
| `simulation/` | 2 — EnergyPlus data generation | Study 2: being extended for tropical offices (own venv kept) |
| `surrogate/` | 3 — ML surrogate models | Study 1 complete; Study 2 retraining after the new dataset |
| `optimiser/` | 4 — surrogate-assisted optimisation | complete (tag `study2-phase4`); own-design check and "why" added in 5.2 |
| `web/` | 5 — **CoolByDesign**, the web tool (FastAPI, React, Docker) | backend and container written (5.2); web pages next (5.3) |

## Studies

- **Study 1 (global, 10 climates; internal reference only).** Frozen at tag `study1-final`
  (same commit as `phase3-gate`, `ab8d509`). A read-only copy sits beside this folder in
  `../Project_study1/` (a git worktree). Study 1's large untracked files (raw EnergyPlus run
  folders, `gpr_heating.pkl`, `optuna.db`, `_archive/`) were moved there on 30 Nov 2026.
  Do not commit inside `../Project_study1/`. To recreate it:
  `git worktree add --detach ../Project_study1 study1-final`.
  If the `Research/` folder is moved, run `git worktree repair`.
- **Study 2 (air-conditioned offices, Sri Lanka and similar tropical climates).** Current work on
  `main`, starting at tag `study2-start`. Plan: `claude/Study2_Execution_Plan.md` (project docs).

## Shared development environment (P-L4)

`venv/` is one Python 3.13 environment for Phase 3 onwards. Create it once on the Mac:

```bash
cd ~/Documents/Msc/Research/Project
bash setup_venv.sh
```

The script installs the exact Phase 2 package versions and adds two path files to the venv,
so `from dataset.assemble import load_dataset`, `from eda import eda_lib` and
`import surrogate` work from any folder without changing anything inside `simulation/`.
Always run Python as `./venv/bin/python` (not a bare `python`).
