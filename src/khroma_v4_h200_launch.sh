#!/usr/bin/env bash
# One-click H200 launch script for KhromA-ChainWave v4.0 (1.057B) Pure-RGB Base Pretraining
set -euo pipefail

PY="${PY:-/opt/anaconda/bin/python}"
WORKDIR="${WORKDIR:-/root/khroma_v4}"
RAW_DIR="${RAW_DIR:-/dev/shm/khroma_v4_raw}"
PACKED_DIR="${PACKED_DIR:-/dev/shm/khroma_v4_packed}"
OUT_DIR="${OUT_DIR:-/root/khroma_v4_out}"
TARGET_GLYPHS="${TARGET_GLYPHS:-3000000000}"
MAX_HOURS="${MAX_HOURS:-14.0}"

cd "$WORKDIR"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1

echo "=== [1/2] Downloading & Packing High-Quality 64K Pretrain Corpora ==="
if [ ! -f "$PACKED_DIR/meta.json" ]; then
    "$PY" prepare_khroma_v4_h200.py \
        --raw_dir "$RAW_DIR" \
        --out_dir "$PACKED_DIR" \
        --extra_local_dir "$WORKDIR/extra_gold" \
        --zh_edu_shards 18 \
        --target_glyphs "$TARGET_GLYPHS"
else
    echo "Packed shards already exist at $PACKED_DIR/meta.json -> skipping prep."
fi

echo "=== [2/2] Launching KhromA-ChainWave v4.0 (1.057B) H200 BF16 Pretraining ==="
RESUME_ARG=""
if [ -f "$OUT_DIR/khroma_v4_1b_base_latest.pt" ]; then
    RESUME_ARG="--resume $OUT_DIR/khroma_v4_1b_base_latest.pt"
    echo "Resuming from $OUT_DIR/khroma_v4_1b_base_latest.pt"
fi

"$PY" train_khroma_v4_h200.py \
    --data_dir "$PACKED_DIR" \
    --out_dir "$OUT_DIR" \
    --micro_batch 16 \
    --grad_accum 8 \
    --target_glyphs "$TARGET_GLYPHS" \
    --max_hours "$MAX_HOURS" \
    --save_every_min 30 \
    --sample_every_steps 500 \
    $RESUME_ARG
