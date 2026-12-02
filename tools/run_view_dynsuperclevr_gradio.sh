#!/usr/bin/env bash
set -euo pipefail

# Activate the DO3D conda environment first. No DISPLAY or GPU is needed.
# One-time install: python -m pip install "gradio==4.44.1"   (last release supporting Python 3.8)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

data_path="../data/dynsuperclevr"
source_path="../data/DynSuperCLEVR"
results_root="../output"   # every */result.pkl from evaluate_dynsuperclevr.py is listed

python -c "import gradio" 2>/dev/null || { echo 'Gradio missing: python -m pip install "gradio==4.44.1"'; exit 1; }

# The viewer picks a free port and prints it; pass --port N to force one.
exec python dynsuperclevr_gradio_viewer.py \
    --data_path "$data_path" \
    --source_path "$source_path" \
    --results_root "$results_root" \
    "$@"
