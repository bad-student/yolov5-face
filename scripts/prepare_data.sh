#!/usr/bin/env bash
# Prepare WIDER FACE dataset for yolov5-face.
# Prerequisite:
#   1) ../datasets/widerface/raw/WIDER_train.zip
#   2) ../datasets/widerface/raw/WIDER_val.zip
#   3) Download 5-landmark annotations (train/label.txt and val/label.txt) from README link
#      and place them at:
#        ../datasets/widerface/original/train/label.txt
#        ../datasets/widerface/original/val/label.txt
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="${ROOT}/../datasets/widerface"
RAW_DIR="${DATA_ROOT}/raw"
ORIG_DIR="${DATA_ROOT}/original"
YOLO_DIR="${DATA_ROOT}/yolo"

mkdir -p "${ORIG_DIR}/train" "${ORIG_DIR}/val" "${YOLO_DIR}/train" "${YOLO_DIR}/val"

if [ ! -d "${ORIG_DIR}/train/images" ]; then
    echo ">>> Unzipping WIDER_train.zip ..."
    unzip -q "${RAW_DIR}/WIDER_train.zip" -d "${ORIG_DIR}"
    mv "${ORIG_DIR}/WIDER_train/images" "${ORIG_DIR}/train/images"
    rmdir "${ORIG_DIR}/WIDER_train"
fi

if [ ! -d "${ORIG_DIR}/val/images" ]; then
    echo ">>> Unzipping WIDER_val.zip ..."
    unzip -q "${RAW_DIR}/WIDER_val.zip" -d "${ORIG_DIR}"
    mv "${ORIG_DIR}/WIDER_val/images" "${ORIG_DIR}/val/images"
    rmdir "${ORIG_DIR}/WIDER_val"
fi

if [ ! -f "${ORIG_DIR}/train/label.txt" ] || [ ! -f "${ORIG_DIR}/val/label.txt" ]; then
    echo "[ERROR] Missing 5-landmark label.txt!"
    echo "Please place train/label.txt and val/label.txt under:"
    echo "  ${ORIG_DIR}/train/label.txt"
    echo "  ${ORIG_DIR}/val/label.txt"
    exit 1
fi

echo ">>> Converting train set to YOLO 5-landmark format..."
python3 "${ROOT}/data/train2yolo.py" "${ORIG_DIR}/train" "${YOLO_DIR}/train"

echo ">>> Converting val set to YOLO format..."
python3 "${ROOT}/data/val2yolo.py" "${ORIG_DIR}" "${YOLO_DIR}/val"

echo ">>> Done! Ready for train.py (--data data/widerface.yaml)."
