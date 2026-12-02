#!/usr/bin/env bash
# Evaluate DO3D V1.0 on the DynSuperCLEVR validation split (99 scenes, 11,880 frames).
# Prints class-wise 3D AP and mAP at IoU 0.25 / 0.50 and saves metrics.json,
# result.pkl and RGB prediction images to OUTPUT_DIR.
#
# Usage (DO3D conda environment active), any variable can be overridden:
#   bash tools/run_eval_do3d.sh
#   GPUS=0 BATCH_SIZE=4 CKPT=/path/to/do3d_v1.0.pth bash tools/run_eval_do3d.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"   # paths below are relative to tools/

GPUS=${GPUS:-0,1}                                     # comma-separated GPU ids
CKPT=${CKPT:-../checkpoints/do3d_v1.0.pth}            # released DO3D V1.0 weights
DATA_PATH=${DATA_PATH:-../data/dynsuperclevr}         # points/, depth/, dyn_infos_val.pkl
SOURCE_PATH=${SOURCE_PATH:-../data/DynSuperCLEVR}     # native RGB frames (visualization only)
OUTPUT_DIR=${OUTPUT_DIR:-../output/do3d_eval_$(date +%Y%m%d_%H%M%S)}
BATCH_SIZE=${BATCH_SIZE:-8}                           # total across GPUs
VISUAL_NUM=${VISUAL_NUM:-10}                          # RGB prediction images; 0 disables
PORT=${PORT:-29990}

NUM_GPUS=$(awk -F, '{print NF}' <<< "$GPUS")

CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
python -m torch.distributed.launch \
    --nproc_per_node="$NUM_GPUS" --master_port="$PORT" evaluate_dynsuperclevr.py --launcher pytorch \
    --cfg_file cfgs/do3d_models/do3d_v1.0.yaml \
    --ckpt "$CKPT" \
    --data_path "$DATA_PATH" \
    --source_path "$SOURCE_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size "$BATCH_SIZE" \
    --visual_num "$VISUAL_NUM"
