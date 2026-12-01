#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_command=${UNIRAG_PYTHON:-python3}
data_directory=${UNIRAG_STUDY_DATA:-data/tamu}
results_directory=${UNIRAG_STUDY_RESULTS:-results/tamu}

"$python_command" scripts/build_official_data.py --output "$data_directory"
"$python_command" -m unittest discover -s tests -v
"$python_command" -m unirag.cli validate \
  --documents "$data_directory/documents.jsonl" --benchmark "$data_directory/benchmark.jsonl"
"$python_command" -m unirag.cli evaluate --config config/evaluation.yml \
  --documents "$data_directory/documents.jsonl" --benchmark "$data_directory/benchmark.jsonl" \
  --output "$results_directory"
