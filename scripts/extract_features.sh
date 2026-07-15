#!/usr/bin/env bash
# Offline feature extraction:
#   noisy speech -> continuous WavLM features  [T, D]
#   target speech -> NanoCodec tokens          [Q, T]
# Writes .npy files + a JSONL manifest consumed by data.TokenPairDataset.
#
# Input: a TSV where each line is "<noisy_wav>\t<target_wav>".
# Run this once per split (train / valid); training then reads the manifests.
set -euo pipefail

cd "$(dirname "$0")/.."

PY=${PY:-/usr/bin/python}
GPU=${GPU:-0}                       # single GPU; shard the TSV for more
WAVLM_LAYER=${WAVLM_LAYER:-6}       # WavLM-large hidden layer to extract

# --- train split ---------------------------------------------------------- #
CUDA_VISIBLE_DEVICES="$GPU" "$PY" src/extract_features.py \
  --pairs    data/train_pairs.tsv \
  --out_dir  feats/train \
  --manifest data/train.jsonl \
  --wavlm_layer "$WAVLM_LAYER" \
  --device cuda

# --- valid split ---------------------------------------------------------- #
CUDA_VISIBLE_DEVICES="$GPU" "$PY" src/extract_features.py \
  --pairs    data/valid_pairs.tsv \
  --out_dir  feats/valid \
  --manifest data/valid.jsonl \
  --wavlm_layer "$WAVLM_LAYER" \
  --device cuda

echo "Done. Manifests: data/train.jsonl, data/valid.jsonl"
