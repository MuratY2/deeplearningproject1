#!/usr/bin/env bash
# Entry script of every Hugging Face job of this project (promptrec.jobs). `python -m promptrec.jobs snapshot`
# uploads it to the results repo with the @...@ fields filled in from configs/jobs.yaml and configs/hub.yaml.
# Kept tiny and stable: what a job does is read from the Hub each time it starts (order.json and the code snapshot
# it names); run-order, from that snapshot, does the rest.
set -euo pipefail

REPO="@REPO@"
FOLDER="@FOLDER@"
ORDER="@ORDER@"
ROOT="@ROOT@"
CODE="@CODE@"
VENV="@VENV@"

mkdir -p "$ROOT"
cd "$ROOT"
python -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --root-user-action=ignore @PACKAGES@
"$VENV/bin/hf" download "$REPO" "$FOLDER/$ORDER" --repo-type dataset --local-dir "$ROOT" --quiet > /dev/null
TARBALL=$("$VENV/bin/python" -c "import json, sys; print(json.load(open(sys.argv[1]))['code'])" "$ROOT/$FOLDER/$ORDER")
"$VENV/bin/hf" download "$REPO" "$TARBALL" --repo-type dataset --local-dir "$ROOT" --quiet > /dev/null
rm -rf "$CODE"
mkdir -p "$CODE"
tar -xzf "$ROOT/$TARBALL" -C "$CODE"
cd "$CODE"
PYTHONPATH="$CODE/src" exec "$VENV/bin/python" -m promptrec.jobs run-order
