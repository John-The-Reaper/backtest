"""Le paquet de données vient du dépôt voisin, jamais d'une copie locale."""

from pathlib import Path

import data_manager
from data_manager import EToroProvider


def test_data_manager_is_the_sibling_package():
    expected = Path(__file__).resolve().parents[2] / "data_manager"
    assert Path(data_manager.__file__).resolve().parent == expected.resolve()
    assert EToroProvider.__module__ == "data_manager.providers.etoro_provider"
