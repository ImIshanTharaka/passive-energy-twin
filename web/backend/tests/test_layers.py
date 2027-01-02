"""test_layers.py - the one-way rule simulation <- surrogate <- optimiser <- web (P-L3), read from the import lines.
Run:  ./venv/bin/python web/backend/tests/test_layers.py"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "optimiser" / "tests"))
from common import run                                                  # noqa: E402

LAYERS = ["simulation", "surrogate", "optimiser", "web"]


def imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out.add(node.module.split(".")[0])
    return out


def check_lower_layers_never_import_higher_ones():
    seen = 0
    for i, layer in enumerate(LAYERS):
        for path in (ROOT / layer).rglob("*.py"):
            if {"_archive", "venv", "node_modules"} & set(path.relative_to(ROOT).parts):
                continue
            seen += 1
            wrong = imports(path) & set(LAYERS[i + 1:])
            assert not wrong, f"{path.relative_to(ROOT)} imports {wrong}"
    assert seen > 50


def check_the_web_code_has_no_formula_library():
    """The web part may use the optimiser and the registry of the surrogate, never the research scripts."""
    allowed = {"surrogate.registry"}
    for path in (ROOT / "web" / "backend").glob("*.py"):
        used = {n.module for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith(("surrogate", "simulation"))}
        assert used <= allowed and not imports(path) & {"numpy", "pandas", "torch", "xgboost"}, (path.name, used)


def check_the_tool_reads_no_research_data():
    """Starting the server must not need the dataset, EnergyPlus or a research script."""
    code = ("import sys; from web.backend import app, service; service.load_models(); "
            "print([m for m in sys.modules if m.startswith(('surrogate.', 'eppy', 'shap', 'matplotlib', 'optuna'))])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    used = set(ast.literal_eval(out.strip().splitlines()[-1]))
    assert used <= {f"surrogate.{m}" for m in ("config", "features", "mlp", "paths", "registry", "uncertainty")}, used


if __name__ == "__main__":
    run("ONE-WAY RULE", [check_lower_layers_never_import_higher_ones, check_the_web_code_has_no_formula_library, check_the_tool_reads_no_research_data])
