#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.tools/python${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PWD/.tools/python/bin:$PATH"
export OPENBLAS_NUM_THREADS="${NANOINFER_JOBS:-2}"
if [[ ${1:-} == cpu ]]; then
  shift
  ctest --test-dir build-cpu --output-on-failure
  python3 tests/loader.py build-cpu/nanoinfer models/cache/tiny/model.nano
  python3 tests/models.py --binary build-cpu/nanoinfer --cpu-only "$@"
else
  ctest --test-dir build --output-on-failure
  python3 tests/loader.py build/nanoinfer models/cache/tiny/model.nano
  python3 tests/models.py "$@"
fi
