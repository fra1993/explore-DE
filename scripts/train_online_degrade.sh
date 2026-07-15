#!/usr/bin/env bash
# Train with ONLINE noise addition (on-the-fly corruption).
# Clean audio is degraded every epoch (reverb / band-limiting / additive noise /
# clipping) at process_sr, then resampled to wavlm_sr before WavLM. The clean
# audio provides the NanoCodec targets. Nothing is pre-extracted or cached, so
# each epoch sees a different corruption of the same utterance.
#
# Inputs are plain text files, one wav path per line:
#   --clean_list / --valid_clean_list : clean speech
#   --noise_list                      : noise clips (mixed at random SNR)
#   --rir_list                        : optional room impulse responses (reverb)
#
# NOTE: extract_device=cuda cannot fork across DataLoader workers, so
# dataloader_num_workers is forced to 0 (the extractors run in the main process).
set -euo pipefail

cd "$(dirname "$0")/.."

NPROC=${NPROC:-8}                   # GPUs per node (set to 1 for a single GPU)
FEATURE_DIM=${FEATURE_DIM:-1024}    # WavLM-large hidden size
# Transformer size preset. Swap for configs/model_base.json (240M) or
# configs/model_large.json (546M); lower BATCH / raise ACCUM if you OOM.
MODEL_CONFIG=${MODEL_CONFIG:-configs/model_small.json}
# NanoCodec variant preset. Swap for configs/codec_1p89kbps.json (8 codebooks,
# 21.5 fps) -- when you do, also raise MAX_TARGET_LEN (see below).
CODEC_CONFIG=${CODEC_CONFIG:-configs/codec_0p6kbps.json}
BATCH=${BATCH:-64}                  # per-GPU batch size
ACCUM=${ACCUM:-2}                   # gradient accumulation steps
# Decoder target length (flattened codec tokens). 0.6kbps@8s -> ~400 (512 ok);
# 1.89kbps@8s -> ~1376 (use 1536, and MAX_TARGET_POSITIONS >= 2048).
MAX_TARGET_LEN=${MAX_TARGET_LEN:-512}
MAX_TARGET_POSITIONS=${MAX_TARGET_POSITIONS:-8192}

# Resume: RESUME=1 continues the latest checkpoint in --output_dir; RESUME=<path>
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

torchrun --standalone --nproc_per_node="$NPROC" src/train.py \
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
  --output_dir runs/online_degrade_v1 \
  "${RESUME_ARGS[@]}"
