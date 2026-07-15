cd /home/fnesp/projects_2026/streaming_DE

# pairs.tsv: each line is "<noisy_wav>\t<target_wav>"
CUDA_VISIBLE_DEVICES=0 /usr/bin/python src/extract_features.py \
  --pairs    data/train_pairs.tsv \
  --out_dir  feats/train \
  --manifest data/train.jsonl \
  --wavlm_layer 6 \
  --device cuda

# do the same for validation
CUDA_VISIBLE_DEVICES=0 /usr/bin/python src/extract_features.py \
  --pairs    data/valid_pairs.tsv \
  --out_dir  feats/valid \
  --manifest data/valid.jsonl \
  --device cuda

torchrun --standalone --nproc_per_node=8 src/train.py \
  --train_manifest data/train.jsonl \
  --valid_manifest data/valid.jsonl \
  --wavlm_feature_dim 1024 --num_codebooks 4 --codebook_size 4096 \
  --group_by_length \
  --per_device_train_batch_size 32 \
  --learning_rate 4e-4 --warmup_steps 1500 --num_train_epochs 12 \
  --output_dir runs/offline_v1
