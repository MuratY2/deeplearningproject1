#!/usr/bin/env bash
# Computes every result of the paper again from the stored prompts and scores of every image (CPU, about 12 minutes),
# then writes the numbers into generated/. Usage: bash reproduce_paper.sh RESULTS_FOLDER
set -euo pipefail
R="${1:?folder with the results}"
python -m promptrec.experiments.seed_test report --data "$R/arms42" --out "$R/arms42"                       # Table III, upper part; Section V-C
python -m promptrec.experiments.writers report --root "$R"                                                  # Table III, lower part; Section V-D
python -m promptrec.analysis.word_match --config configs/word_match_new.yaml --root "$R" --out "$R/words"   # Table II; Section V-A
python -m promptrec.experiments.paper_numbers --root "$R" --out generated                                   # all numbers and figures of the text
