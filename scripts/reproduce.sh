#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_command=${UNIRAG_PYTHON:-python3}

"$python_command" scripts/build_demo_data.py
"$python_command" -m unittest discover -s tests -v
"$python_command" -m unirag.cli validate
"$python_command" -m unirag.cli evaluate --config config/evaluation.yml --output results/latest
