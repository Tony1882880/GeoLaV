#!/usr/bin/env bash
set -euo pipefail

# GeoLaV Stage I Data Generation:
# Synthesize 5 geometry-consistent novel views per RefCOCO/+/g image (Paper Sec. 3.2 & 4.1)

COCO_DIR="${COCO_DIR:-data/coco}"
DEPTH_MODEL="${DEPTH_MODEL:-pi3}"     # pi3 | vggt | depth_anything_v2
NUM_VIEWS="${NUM_VIEWS:-5}"           # Paper Sec. 4.1: 5 novel views per single-view input
TRAJECTORY="${TRAJECTORY:-random}"    # random | linear | polyline | curved

python data_generation/extract_depth.py \
    --data_path "${COCO_DIR}/train2014" \
    --output_path "${COCO_DIR}/train2014_depth" \
    --refcoco_dir "${COCO_DIR}" \
    --model "${DEPTH_MODEL}"

python data_generation/generate_novel_views.py \
    --data_path "${COCO_DIR}/train2014" \
    --depth_path "${COCO_DIR}/train2014_depth" \
    --output_path "${COCO_DIR}/train2014_novel" \
    --refcoco_dir "${COCO_DIR}" \
    --num_views "${NUM_VIEWS}" \
    --trajectory "${TRAJECTORY}"
