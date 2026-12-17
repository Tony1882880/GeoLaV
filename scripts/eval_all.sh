#!/usr/bin/env bash
set -euo pipefail

# GeoLaV Evaluation Scripts (Ref-YouTube-VOS, Ref-DAVIS17, MeViS)
# Usage:
#   bash scripts/eval_all.sh ytvos  <ckpt_path> [exp_name]
#   bash scripts/eval_all.sh davis  <ckpt_path> [exp_name]
#   bash scripts/eval_all.sh mevis  <ckpt_path> [exp_name] [valid|valid_u]

BENCHMARK="${1:?Specify benchmark: ytvos | davis | mevis}"
CKPT="${2:?Specify checkpoint path}"
EXP_NAME="${3:-eval_${BENCHMARK}}"

case "${BENCHMARK}" in
    ytvos)
        python inference_ytvos.py \
            --resume "${CKPT}" \
            --name_exp "${EXP_NAME}" \
            --HSA \
            --use_cme_head \
            --num_frames 6
        (cd "output/${EXP_NAME}" && zip -qq -r Annotations.zip Annotations)
        echo "Submission archive created at output/${EXP_NAME}/Annotations.zip"
        ;;
    davis)
        # Paper Sec. 4.1: Evaluated directly using the model trained on Ref-YouTube-VOS
        python inference_davis.py \
            --resume "${CKPT}" \
            --name_exp "${EXP_NAME}" \
            --HSA \
            --use_cme_head \
            --num_frames 6
        ;;
    mevis)
        SPLIT="${4:-valid}"
        python inference_mevis.py \
            --resume "${CKPT}" \
            --name_exp "${EXP_NAME}" \
            --split "${SPLIT}" \
            --HSA \
            --use_cme_head \
            --num_frames 6
        if [ "${SPLIT}" = "valid" ]; then
            (cd "output/${EXP_NAME}/Annotations" && zip -qq -r ../Annotations.zip .)
            echo "Submission archive created at output/${EXP_NAME}/Annotations.zip"
        fi
        ;;
    *)
        echo "Unknown benchmark '${BENCHMARK}'. Choose one of: ytvos | davis | mevis"
        exit 1
        ;;
esac
