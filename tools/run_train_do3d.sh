#!/usr/bin/env bash
# Train DO3D V1.0 (LION-Mamba) on DynSuperCLEVR from scratch.
# Settings used for the released model: 2x A100 80GB, global batch 32,
# 80-epoch Adam one-cycle schedule (LR 0.003), SyncBN, fixed random seed.
#
# Usage (DO3D conda environment active), any variable can be overridden:
#   bash tools/run_train_do3d.sh
#   GPUS=0,1,2,3 BATCH_SIZE=64 bash tools/run_train_do3d.sh
# Outputs: output/do3d_models/do3d_v1.0/<EXTRA_TAG>/ (ckpt/, logs, TensorBoard).
# Re-running with the same EXTRA_TAG resumes from the latest checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"   # paths below are relative to tools/

GPUS=${GPUS:-0,1}
BATCH_SIZE=${BATCH_SIZE:-32}      # total across GPUs
EPOCHS=${EPOCHS:-80}
WORKERS=${WORKERS:-4}             # data-loader workers per GPU
EXTRA_TAG=${EXTRA_TAG:-default}
PORT=${PORT:-29989}

NUM_GPUS=$(awk -F, '{print NF}' <<< "$GPUS")

CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
python -m torch.distributed.launch \
    --nproc_per_node="$NUM_GPUS" --master_port="$PORT" train.py --tcp_port "$PORT" --launcher pytorch \
    --cfg_file cfgs/do3d_models/do3d_v1.0.yaml \
    --extra_tag "$EXTRA_TAG" \
    --batch_size "$BATCH_SIZE" --epochs "$EPOCHS" --max_ckpt_save_num 4 --workers "$WORKERS" \
    --sync_bn --fix_random_seed --logger_iter_interval 10
