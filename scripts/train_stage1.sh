#!/usr/bin/env bash
set -euo pipefail

# GeoLaV Stage I: Monocular Geometry Pretraining (MGP)
# Paper Sec. 4.1: RefCOCO/+/g + 5 synthesized novel views, DINOv3-ViT-L teacher,
# 6 epochs, lr 1e-4 decayed to 2e-5 (gamma=0.2 at epoch 4), 4x NVIDIA A100 GPUs.

NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-29501}"
EXP_NAME="${EXP_NAME:-geolav_stage1_mgp}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VFM_TEACHER="${VFM_TEACHER:-facebook/dinov3-vitl16-pretrain-lvd1689m}"

torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    main_stage1.py \
    --name_exp "${EXP_NAME}" \
    --dataset_file all \
    --coco_path data/coco \
    --novel_dir train2014_novel \
    --num_novel_views 5 \
    --vfm_teacher "${VFM_TEACHER}" \
    --teacher_3d none \
    --lambda_vfm 0.4 \
    --epochs 6 \
    --lr 1e-4 \
    --lr_drop 4 \
    --lr_gamma 0.2 \
    --clip_max_norm 0.1 \
    --batch_size "${BATCH_SIZE}" \
    --HSA \
    --use_cme_head \
    --augm_resize \
    --disable_pred_obj_score
