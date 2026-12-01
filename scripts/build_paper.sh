#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
project_directory=$PWD
python_command=${UNIRAG_PYTHON:-python3}
tectonic_command=${UNIRAG_TECTONIC:-tectonic}
mkdir -p deliverables
"$python_command" scripts/build_paper_assets.py

output_directory=$(mktemp -d)
trap 'rm -f "$output_directory"/Study.*; rmdir "$output_directory"' EXIT
cd paper
if command -v "$tectonic_command" >/dev/null 2>&1; then
    "$tectonic_command" --untrusted --outdir "$output_directory" Study.tex
elif command -v pdflatex >/dev/null 2>&1; then
    for pass in 1 2 3; do
        pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
            -output-directory="$output_directory" Study.tex >"$output_directory/Study.stdout" || {
            cat "$output_directory/Study.stdout" >&2
            exit 1
        }
    done
else
    echo 'Install Tectonic or a TeX distribution providing pdflatex to build the PDF.' >&2
    exit 1
fi
cp "$output_directory/Study.pdf" "$project_directory/deliverables/Final_Research_Paper.pdf"
