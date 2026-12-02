#!/usr/bin/env bash
set -euo pipefail

# Activate the DO3D conda environment first. No DISPLAY is needed.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

frame="1050_00040"
data_path="../data/dynsuperclevr"
points_path="$data_path/points/$frame.npz"
boxes_path="$data_path/dyn_infos_val.pkl"
output_dir="../output/dynsuperclevr_browser/$frame"
port=8766

python view_dynsuperclevr_open3d.py \
    --points "$points_path" \
    --boxes "$boxes_path" \
    --frame "$frame" \
    --html "$output_dir/index.html"

echo "Forward port $port in your IDE, then open http://localhost:$port/"
echo "Drag to rotate; scroll to zoom; use the toolbar to pan/reset. Ctrl+C stops the server."
exec python -m http.server "$port" --bind 127.0.0.1 --directory "$output_dir"
