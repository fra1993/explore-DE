#!/usr/bin/env bash
# Multi-GPU (and optionally multi-node) ONLINE training with on-the-fly noise.
#
# Each DDP rank owns one GPU and runs its OWN WavLM + NanoCodec extractor on that
# GPU (built lazily inside the dataset; HF Trainer calls set_device(local_rank),
# so the bare "cuda" device resolves to the rank's local GPU). Because CUDA
# extraction cannot fork, dataloader_num_workers is forced to 0 per rank.
#
# The encoder consumes TWO aligned streams of the noisy input -- WavLM features
# and the noisy audio's NanoCodec tokens -- both produced on the fly by the same
# extractors (no extra flags, no extra models). The decoder predicts all
# codebooks of each frame in parallel.
#
# GPU memory per rank must hold: the seq2seq model + WavLM-large + NanoCodec +
# activations. If you OOM, lower --per_device_train_batch_size or add
# --gradient_checkpointing.
#
# Effective batch = per_device_train_batch_size * grad_accum * (NNODES*NPROC).
#
# Single node (default):
#   NPROC=8 scripts/train_online_multigpu.sh
#
# Multi node (run on every node, changing NODE_RANK):
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 NPROC=8 \
#     scripts/train_online_multigpu.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# --- distributed topology ------------------------------------------------- #
NPROC=${NPROC:-8}                   # GPUs per node
NNODES=${NNODES:-1}                 # number of nodes
NODE_RANK=${NODE_RANK:-0}           # rank of THIS node (0-based)
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

# --- training knobs ------------------------------------------------------- #
FEATURE_DIM=${FEATURE_DIM:-1024}    # WavLM-large hidden size
# Transformer size preset. Default is base (~240M); swap for configs/model_small.json
# (~75M) or configs/model_large.json (~546M). Lower BATCH / raise ACCUM if you OOM.
MODEL_CONFIG=${MODEL_CONFIG:-configs/model_base.json}
# NanoCodec variant preset. Default is 1.89kbps (8 codebooks x 2048 @ 21.5 fps);
# swap for configs/codec_0p6kbps.json (4 codebooks x 4096 @ 12.5 fps).
CODEC_CONFIG=${CODEC_CONFIG:-configs/codec_1p89kbps.json}
BATCH=${BATCH:-16}                  # per-GPU batch size
ACCUM=${ACCUM:-2}                   # gradient accumulation steps
# Decoder target length in FRAMES (each frame = num_codebooks parallel codes).
# @8s: 0.6kbps@12.5fps -> ~100 frames; 1.89kbps@21.5fps -> ~172 frames. 512
# leaves ample headroom for either codec.
MAX_TARGET_LEN=${MAX_TARGET_LEN:-512}
MAX_TARGET_POSITIONS=${MAX_TARGET_POSITIONS:-8192}
OUTPUT_DIR=${OUTPUT_DIR:-runs/online_degrade_ddp}

# Resume: RESUME=1 continues the latest checkpoint in OUTPUT_DIR; RESUME=<path>
# resumes a specific checkpoint dir. Unset -> fresh run.
RESUME=${RESUME:-}
RESUME_ARGS=()
if [[ -n "$RESUME" ]]; then
  if [[ "$RESUME" == "1" || "$RESUME" == "true" ]]; then
    RESUME_ARGS=(--resume_from_checkpoint)
  else
    RESUME_ARGS=(--resume_from_checkpoint "$RESUME")
  fi
fi

if [[ "$NNODES" -gt 1 ]]; then
  RDZV=(--nnodes "$NNODES" --node_rank "$NODE_RANK" \
        --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
else
  RDZV=(--standalone --nnodes 1)
fi

torchrun "${RDZV[@]}" --nproc_per_node="$NPROC" src/train.py \
  --degrade \
  --model_config     "$MODEL_CONFIG" \
  --codec_config     "$CODEC_CONFIG" \
  --clean_list       /home/fnesp/projects/TD2DNet/maskgit_speech_restoration/lists/speech_train.txt \
  --valid_clean_list /home/fnesp/projects/TD2DNet/maskgit_speech_restoration/lists/vctk_test_clean.txt \
  --noise_list       /home/fnesp/projects/TD2DNet/maskgit_speech_restoration/lists/noise.txt \
  --rir_list         /home/fnesp/projects/TD2DNet/maskgit_speech_restoration/lists/rir.txt \
  --process_sr 48000 --wavlm_sr 16000 \
  --clip_seconds 8.0 \
  --wavlm_feature_dim "$FEATURE_DIM" \
  --max_source_len 512 --max_target_len "$MAX_TARGET_LEN" \
  --max_target_positions "$MAX_TARGET_POSITIONS" \
  --group_by_length \
  --extract_device cuda \
  --dataloader_num_workers 0 \
  --per_device_train_batch_size "$BATCH" \
  --gradient_accumulation_steps "$ACCUM" \
  --learning_rate 4e-4 --weight_decay 0.01 \
  --warmup_steps 1500 --num_train_epochs 12 \
  --logging_steps 50 --eval_steps 1000 --save_steps 1000 \
  --output_dir "$OUTPUT_DIR" \
  "${RESUME_ARGS[@]}"
