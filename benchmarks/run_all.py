"""Lance chaque moteur sur chaque épreuve, un processus à la fois, puis écrit les résultats.

    uv run --locked python benchmarks/run_all.py [--moteurs noxa,vectorbt] [--rapide]

Chaque adaptateur de `engines/` déclare ses dépendances dans son en-tête : `uv` lui crée son propre
environnement, sans toucher au lock du projet. Résultats : `benchmarks/results/<moteur>.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT_S = 300
SWEEPS = [f"balayage_{n}" for n in (1, 12, 48, 192)]
# épreuve publiée -> (épreuve de l'adaptateur, données)
CASES = {
    "un_actif": ("un_actif", "un"), "coupe": ("coupe", "coupe"), "carnet": ("carnet", "carnet"),
    "panel_2000": ("panel", "petit"), "panel_24000": ("panel", "base"),
    "panel_80000": ("panel", "long"), "panel_240000": ("panel", "très_long"),
    "stops": ("stops", "base"), **{name: (name, "base") for name in SWEEPS},
}  # fmt: skip


def machine():
    brand = ["sysctl", "-n", "machdep.cpu.brand_string"]
    cpu = subprocess.run(brand, capture_output=True, text=True, check=False).stdout.strip()
    return {
        "processeur": cpu or platform.processor(), "cœurs": os.cpu_count(),
        "système": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "date": dt.datetime.now(dt.UTC).date().isoformat(),
    }  # fmt: skip


def launch(script, *args, **variables):
    """Résultat d'un processus neuf, ou la raison de son échec."""
    # Noxa tourne dans l'environnement verrouillé du projet, les autres dans le leur
    own = script.stem == "noxa_engine"
    command = [sys.executable] if own else ["uv", "run", "--quiet", "--script"]
    start = time.perf_counter()
    try:
        done = subprocess.run([*command, str(script), *args], capture_output=True, text=True,
                              timeout=LIMIT_S, check=False, env=os.environ | variables)  # fmt: skip
    except subprocess.TimeoutExpired:
        return {"échec": f"arrêté après {LIMIT_S} s"}
    found = [line[2:] for line in done.stdout.splitlines() if line.startswith("@@")]
    if not found:
        lines = done.stderr.strip().splitlines() or ["aucune sortie"]
        return {"échec": ([x for x in lines if "Error" in x] or lines)[-1][:300]}
    return {**json.loads(found[0]), "processus_s": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--moteurs", help="liste séparée par des virgules, tous par défaut")
    parser.add_argument("--rapide", action="store_true", help="sans les grands panels")
    options = parser.parse_args()
    scripts = {p.stem.removesuffix("_engine"): p for p in sorted(HERE.glob("engines/*_engine.py"))}
    chosen = options.moteurs.split(",") if options.moteurs else list(scripts)
    with tempfile.TemporaryDirectory(prefix="noxa-bench") as folder:
        subprocess.run([sys.executable, str(HERE / "engines/make_data.py"), folder], check=True)
        for name in chosen:
            script, results = scripts[name], {}
            command = [sys.executable] if name == "noxa" else ["uv", "run", "--quiet", "--script"]
            listing = subprocess.run([*command, str(script)], capture_output=True, text=True,
                                     check=True)  # fmt: skip
            tasks = json.loads(listing.stdout.strip().splitlines()[-1])
            for case, (task, data) in CASES.items():
                if task not in tasks or (options.rapide and case.endswith("0000")):
                    continue
                smaller = {"panel_80000": "panel_24000", "panel_240000": "panel_80000"}.get(case)
                before = results.get(smaller, {})
                if smaller and before.get("froid_ms", 1e9) * 3 > LIMIT_S * 1000 / 5:
                    results[case] = {"échec": "non lancé : trop lent sur la taille précédente"}
                else:
                    results[case] = launch(script, task, f"{folder}/{data}.npz")
                shown = results[case].get("échec") or f"{results[case]['chaud_ms']:.2f} ms"
                print(f"{name:18} {case:14} {shown}", flush=True)
            if name == "noxa":
                results["panel_24000_un_cœur"] = launch(
                    script, "panel", f"{folder}/base.npz", NUMBA_NUM_THREADS="1"
                )
            output = {"moteur": name, "machine": machine(), "résultats": results}
            path = HERE / "results" / f"{name}.json"
            path.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
