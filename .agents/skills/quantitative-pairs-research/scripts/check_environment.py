"""Read-only workspace diagnostic; prints no environment values or credentials."""

import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path


def main():
    backtest = Path(__file__).resolve().parents[4]
    data_manager = backtest.parent / "data_manager"
    spec = importlib.util.find_spec("data_manager")
    checks = {
        "backtest_project": (backtest / "pyproject.toml").is_file(),
        "data_manager_project": (data_manager / "pyproject.toml").is_file(),
        "project_environment": Path(sys.prefix).resolve() == (backtest / ".venv").resolve(),
        "canonical_data_manager": bool(
            spec and spec.origin and Path(spec.origin).resolve().parent == data_manager.resolve()
        ),
        "no_shadow_package": not (backtest / "data_manager").exists(),
        "acquisition_skill": (backtest / ".agents/skills/data-manager/SKILL.md").is_file(),
        "research_skill": (
            data_manager / ".agents/skills/quantitative-pairs-research/SKILL.md"
        ).is_file(),
        "project_instructions": all(
            (root / "AGENTS.md").is_file() for root in (backtest, data_manager)
        ),
    }
    versions = {}
    for package in (
        "market-data-manager",
        "backtest-lib",
        "numpy",
        "pandas",
        "vectorbt",
        "statsmodels",
        "pyarrow",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            checks[f"installed_{package}"] = False
    print(
        json.dumps(
            {
                "status": "ok" if all(checks.values()) else "error",
                "checks": checks,
                "python": sys.version.split()[0],
                "executable": sys.executable,
                "data_manager_import": spec.origin if spec else None,
                "versions": versions,
            },
            indent=2,
        )
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
