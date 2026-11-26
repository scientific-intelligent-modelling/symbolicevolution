#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the verified CPython 3.12 executable}"
export TMPDIR="$PROJECT_ROOT/.agent/work/SRH-DEEPSEEK-001/temporary"
export PYTHON_JULIAPKG_PROJECT="$PROJECT_ROOT/.agent/work/SYMBOLIC-EVOLUTION-001/julia_env"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export JULIA_NUM_THREADS=2
mkdir -p "$TMPDIR"
exec "$PYTHON_BIN" reproduction/run_main.py "$@"
