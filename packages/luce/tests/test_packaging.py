"""Garde-fou : chaque sous-package du dépôt doit être déclaré dans pyproject.toml."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_subpackages_are_declared():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    setuptools = config["tool"]["setuptools"]
    on_disk = {
        f"data_manager.{d.name}"
        for d in ROOT.iterdir()
        if d.is_dir() and (d / "__init__.py").is_file() and d.name != "tests"
    }
    declared = set(setuptools["packages"])
    mapped = set(setuptools["package-dir"])
    assert on_disk <= declared, f"absents de packages: {sorted(on_disk - declared)}"
    assert on_disk <= mapped, f"absents de package-dir: {sorted(on_disk - mapped)}"
