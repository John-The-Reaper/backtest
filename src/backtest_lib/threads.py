"""Deux façons d'occuper les cœurs : par colonne dans un noyau, ou par tâche en threads.

Un noyau numba `parallel=True` répartit les actifs sur les cœurs. C'est le bon choix
pour un run seul, mais pas pour un balayage : chaque combinaison y passe aussi du temps
dans du Python sur un seul cœur, et la couche de threads par défaut de numba
(`workqueue`) n'accepte pas deux appels simultanés à un noyau parallèle (le processus
s'arrête net).

`column_kernel` compile donc chaque noyau deux fois, à partir du même code :

- la variante parallèle, prise par défaut ;
- une variante série qui relâche le verrou de l'interpréteur (`nogil`), prise dans un
  thread de travail ouvert par `map_tasks`.

Les deux exécutent les mêmes instructions colonne par colonne : seule la répartition
sur les cœurs change. Une tâche confiée à `map_tasks` ne doit appeler aucun noyau
`parallel=True` qui ne passe pas par `column_kernel` ; `Strategy.thread_safe` le déclare.
"""

from __future__ import annotations

import functools
import os
import threading
import types
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from numba import njit

_state = threading.local()


def in_worker() -> bool:
    """Vrai dans un thread de `map_tasks` : les noyaux y tournent en série."""
    return getattr(_state, "serial", False)


class serial_kernels:
    """Contexte : les noyaux de ce thread prennent leur variante série."""

    def __enter__(self) -> None:
        self._before = in_worker()
        _state.serial = True

    def __exit__(self, *exc: object) -> None:
        _state.serial = self._before


def column_kernel(fn: Callable | None = None, *, cache: bool = True) -> Any:
    """Décorateur : noyau parallèle par colonne, doublé d'une variante série sans GIL.

    L'objet renvoyé s'appelle depuis Python (pas depuis un autre noyau numba) ; ses
    attributs `parallel` et `serial` donnent les deux fonctions compilées.
    """

    def build(py_func: Callable) -> Callable:
        parallel = njit(cache=cache, parallel=True)(py_func)
        # même code, autre nom : numba range son cache par nom qualifié
        clone = types.FunctionType(
            py_func.__code__,
            py_func.__globals__,
            py_func.__name__ + "_serial",
            py_func.__defaults__,
            py_func.__closure__,
        )
        clone.__qualname__ = py_func.__qualname__ + "_serial"
        clone.__module__ = py_func.__module__
        clone.__kwdefaults__ = py_func.__kwdefaults__
        serial = njit(cache=cache, nogil=True)(clone)

        @functools.wraps(py_func)
        def dispatch(*args: Any) -> Any:
            if getattr(_state, "serial", False):
                return serial(*args)
            return parallel(*args)

        dispatch.parallel = parallel  # type: ignore[attr-defined]
        dispatch.serial = serial  # type: ignore[attr-defined]
        return dispatch

    return build if fn is None else build(fn)


def default_workers() -> int:
    """Nombre de threads par défaut : les cœurs disponibles, 16 au plus."""
    try:
        count = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        count = os.cpu_count() or 1
    return max(1, min(count, 16))


def map_tasks[T, R](
    task: Callable[[T], R], items: Iterable[T], workers: int | None = None
) -> list[R]:
    """`[task(item) for item in items]`, réparti sur `workers` threads, ordre conservé.

    Dans les threads, les noyaux prennent leur variante série. Avec un seul thread, ou
    une seule tâche, tout reste dans le thread appelant, noyaux en parallèle. Une
    variante pas encore compilée l'est par le premier thread qui l'appelle : numba
    sérialise les compilations.
    """
    todo: Sequence[T] = list(items)
    count = default_workers() if workers is None else int(workers)
    if count < 1:
        raise ValueError("workers doit être >= 1")
    count = min(count, len(todo))
    if count <= 1 or in_worker():
        return [task(item) for item in todo]

    def guarded(item: T) -> R:
        with serial_kernels():
            return task(item)

    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="backtest") as pool:
        return list(pool.map(guarded, todo))
