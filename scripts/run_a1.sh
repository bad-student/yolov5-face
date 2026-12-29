#!/usr/bin/env bash
# Platform A — Experiment A1: yolov5s-face (C3) vs yolov5n-face (ShuffleV2)
# Designed for single RTX 3090 (24GB). Run inside tmux.
set -euo pipefail

EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-64}"
IMG_SIZE="${IMG_SIZE:-640}"
VAL_IMGS="${VAL_IMGS:-../datasets/widerface/original/val/images}"

for MODEL in yolov5n yolov5s; do
    NAME="A1_${MODEL}"
    echo "==================== Training ${NAME} ===================="
    CUDA_VISIBLE_DEVICES=0 python3 train.py \
        --data data/widerface.yaml \
        --cfg "models/${MODEL}.yaml" \
        --weights '' \
        --batch-size "${BATCH}" \
        --epochs "${EPOCHS}" \
        --img-size "${IMG_SIZE}" \
        --name "${NAME}" \
        --exist-ok

    BEST="runs/train/${NAME}/weights/best.pt"
    SAVE_TXT="widerface_evaluate/widerface_txt_${NAME}"

    echo "==================== Evaluating ${NAME} ===================="
    rm -rf "${SAVE_TXT}"
    python3 test_widerface.py \
        --weights "${BEST}" \
        --img-size "${IMG_SIZE}" \
        --dataset_folder "${VAL_IMGS}" \
        --save_folder "${SAVE_TXT}"

    (cd widerface_evaluate && python3 evaluation.py -p "./widerface_txt_${NAME}/")

    echo "==================== Exporting ONNX ${NAME} ===================="
    python3 export.py --weights "${BEST}" --img_size "${IMG_SIZE}" "${IMG_SIZE}" --batch_size 1 --simplify
    python3 scripts/benchmark.py --cfg "models/${MODEL}.yaml" --onnx "${BEST%.pt}.onnx" --img-size "${IMG_SIZE}"
done
