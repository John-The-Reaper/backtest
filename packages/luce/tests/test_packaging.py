"""Garde-fou : un dossier de code sans __init__.py serait oublié à l'installation."""

from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "luce"


def test_every_code_folder_is_a_package():
    folders = {path.parent for path in SOURCE.rglob("*.py")}
    assert len(folders) > 10
    assert not [str(f) for f in folders if not (f / "__init__.py").is_file()]
