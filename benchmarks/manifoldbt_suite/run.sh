#!/bin/bash
# Rejoue les tests sur barres de manifoldbt avec Noxa en plus. Dure environ 20 minutes.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
packages="$here/../../packages"
work="$(mktemp -d)"
commit=0dfbe343456efea1304974372fdbc6afa9ab06b2
git clone -q https://github.com/manifoldbt/manifoldbt "$work/src"
git -C "$work/src" checkout -q "$commit"
git -C "$work/src" apply "$here/harness.patch"
suite="$work/src/benchmarks/vs_vectorbt"
cp "$here/engine_noxa.py" "$suite/"
uv venv -q --python 3.12 "$work/env"
export VIRTUAL_ENV="$work/env"
uv pip install -q -r "$suite/requirements-lock.txt" manifoldbt==0.37.0
uv pip install -q --no-deps -r "$suite/requirements-nautilus.txt"
uv pip install -q -e "$packages/luce" -e "$packages/noxa"
cd "$suite"
"$work/env/bin/python" -W ignore bench.py --bars 100000 1000000 10000000 --reps 5 \
  --cold-start-reps 3 --out "$here/results.json"
"$work/env/bin/python" "$here/make_table.py"
