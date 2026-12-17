#!/usr/bin/env bash
set -euo pipefail

# GeoLaV Stage II: Geometry-Aware Distillation (GAD) on Ref-YouTube-VOS
# Paper Sec. 4.1: Initialized from Stage I weights, Pi3 + DINOv3-ViT-L teachers,
# 4 epochs, lr = 2e-6, 4x NVIDIA A100 GPUs. Evaluated on Ref-YouTube-VOS & Ref-DAVIS17.

NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-29502}"
STAGE1_CKPT="${1:-output/geolav_stage1_mgp/checkpoint.pth}"
EXP_NAME="${EXP_NAME:-geolav_stage2_ytvos}"
BATCH_SIZE="${BATCH_SIZE:-4}"
VFM_TEACHER="${VFM_TEACHER:-facebook/dinov3-vitl16-pretrain-lvd1689m}"
TEACHER_3D="${TEACHER_3D:-pi3}"
TEACHER_3D_PATH="${TEACHER_3D_PATH:-}"

EXTRA_ARGS=()
if [ -n "${TEACHER_3D_PATH}" ]; then
    EXTRA_ARGS+=(--teacher_3d_path "${TEACHER_3D_PATH}")
fi

torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    main_stage2.py \
    --name_exp "${EXP_NAME}" \
    --resume "${STAGE1_CKPT}" \
    --dataset_file ytvos \
    --ytvos_path data/ref-youtube-vos \
    --vfm_teacher "${VFM_TEACHER}" \
    --teacher_3d "${TEACHER_3D}" \
    --lambda_vfm 0.2 \
    --lambda_3d 0.2 \
    --epochs 4 \
    --lr 2e-6 \
    --batch_size "${BATCH_SIZE}" \
    --num_frames 6 \
    --HSA \
    --use_cme_head \
    "${EXTRA_ARGS[@]}"
