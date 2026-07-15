#!/usr/bin/env bash
# Train on PRE-EXTRACTED features (fast path, no audio decoding at train time).
# Reads the JSONL manifests produced by scripts/extract_features.sh, each line:
#   {"wavlm_feats": "feats/train/utt0000000.wavlm.npy",
#    "codec_tokens": "feats/train/utt0000000.codec.npy"}
#
# Precision is auto-selected: bf16 on H100/H200, fp16 on V100.
set -euo pipefail

cd "$(dirname "$0")/.."

NPROC=${NPROC:-8}                   # GPUs per node (set to 1 for a single GPU)
FEATURE_DIM=${FEATURE_DIM:-1024}    # WavLM-large hidden size

torchrun --standalone --nproc_per_node="$NPROC" src/train.py \
  --train_manifest data/train.jsonl \
  --valid_manifest data/valid.jsonl \
  --wavlm_feature_dim "$FEATURE_DIM" \
  --num_codebooks 4 --codebook_size 4096 \
  --max_source_len 512 --max_target_len 512 \
  --group_by_length \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 32 \
  --gradient_accumulation_steps 1 \
  --dataloader_num_workers 4 \
  --learning_rate 4e-4 --weight_decay 0.01 \
  --warmup_steps 1500 --num_train_epochs 12 \
  --logging_steps 50 --eval_steps 1000 --save_steps 1000 \
  --output_dir runs/offline_v1
