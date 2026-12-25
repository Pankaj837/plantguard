#!/bin/bash
# Rebuilds everything from the public data: download (1.4 GB), convert, every stage, every report.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-python}
$PY -m src.plantguard.data download
$PY -m src.plantguard.data convert
$PY -m src.plantguard.run_baselines
$PY -m src.plantguard.run_deep
$PY -m src.plantguard.compare
$PY -m src.plantguard.curves
$PY -m src.plantguard.diagnose train
$PY -m src.plantguard.diagnose test
$PY -m src.plantguard.run_rootcause
$PY -m src.plantguard.endtoend
$PY -m src.plantguard.run_notes
$PY -m src.plantguard.fresh
$PY -m src.plantguard.checks
$PY -m src.plantguard.bundle
$PY -m src.plantguard.make_results
$PY -m pytest -q
