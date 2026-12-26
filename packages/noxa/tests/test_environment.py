"""Les deux paquets viennent de ce dépôt, et Luce ne dépend jamais de Noxa."""

import ast
from pathlib import Path

import luce
import noxa
from luce import EToroProvider

PACKAGES = Path(__file__).resolve().parents[2]


def test_both_packages_come_from_this_repository():
    assert Path(luce.__file__).resolve().parent == PACKAGES / "luce/src/luce"
    assert Path(noxa.__file__).resolve().parent == PACKAGES / "noxa/src/noxa"
    assert EToroProvider.__module__ == "luce.providers.etoro_provider"


def test_luce_never_imports_noxa():
    files = list((PACKAGES / "luce/src/luce").rglob("*.py"))
    assert files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module]
            assert not any(n.split(".")[0] == "noxa" for n in names), path
