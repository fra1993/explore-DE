# WavLM → NanoCodec seq2seq (speech enhancement / denoising)

Encoder–decoder transformer that maps **continuous WavLM features** (from *noisy*
speech) to **NanoCodec tokens** (of *target* speech). The encoder ingests raw
WavLM hidden states `[T, D]` through a linear projection (no k-means
quantisation); the decoder is an integer token stream with its own embedding
table trained from scratch.

## Why not `EncoderDecoderModel` + `Gemma2`

`EncoderDecoderModel` needs a decoder with cross-attention, but
`Gemma2DecoderLayer` has none — the `add_cross_attention=True` flag is accepted
but ignored, so the decoder would never see the encoder output. This project
reimplements the Gemma2 blocks (RMSNorm `(1+w)`, RoPE, grouped-query attention,
GeGLU, four-norm sandwich, embedding scaling) and **adds real cross-attention**
to every decoder layer.

## Token spaces

- **Source (WavLM):** continuous features of dimension `feature_dim`
  (wavlm-large = 1024), projected to the model hidden size. `SourceSpec`.
- **Target (NanoCodec):** `Q` codebooks × `S` entries, flattened frame-major to
  a single stream where codebook `q`'s code `c` → `c + q*S`, plus PAD/BOS/EOS.
  `TargetSpec` (default `Q=4, S=4096` for the 0.6 kbps / 12.5 fps model).

## Files

| File | Purpose |
|------|---------|
| [src/config.py](src/config.py) | `SourceSpec`, `TargetSpec`, `Seq2SeqAudioConfig`, `DataConfig` |
| [src/vocab.py](src/vocab.py) | flatten / un-flatten NanoCodec codes, add specials |
| [src/model.py](src/model.py) | Gemma2-style encoder-decoder + cross-attention + KV-cached `generate` |
| [src/data.py](src/data.py) | `TokenPairDataset` + `DualStreamCollator` (teacher forcing) |
| [src/train.py](src/train.py) | HF `Trainer` entry point (auto bf16/fp16, multi-GPU) |
| [src/extract_features.py](src/extract_features.py) | audio → WavLM features / NanoCodec tokens + manifest |
| [src/infer.py](src/infer.py) | WavLM features → predicted `[Q, T]` NanoCodec tokens |
| [scripts/smoke_test.py](scripts/smoke_test.py) | end-to-end synthetic self-test |

## Data format

Each manifest is JSONL, one object per line:

```json
{"wavlm_feats": "feats/utt0000001.wavlm.npy", "codec_tokens": "feats/utt0000001.codec.npy"}
```

- `wavlm_feats`: `.npy` float array `[T_src, D]` (continuous WavLM features).
- `codec_tokens`: `.npy` int array `[Q, T_tgt]` (or `[T_tgt]` for one codebook).

## Quick start

```bash
# 0. sanity check (no data needed)
python scripts/smoke_test.py

# 1. extract features (fill in your WavLM + NanoCodec checkpoints first)
python src/extract_features.py --pairs pairs.tsv --out_dir feats \
    --manifest data/train.jsonl

# 2. train (single node, all GPUs)
torchrun --nproc_per_node=8 src/train.py \
    --train_manifest data/train.jsonl --valid_manifest data/valid.jsonl \
    --wavlm_feature_dim 1024 --num_codebooks 4 --codebook_size 4096 \
    --output_dir runs/exp1

# 3. inference
python src/infer.py --ckpt runs/exp1 --wavlm feats/utt0000001.wavlm.npy \
    --out pred_codec.npy --sample --top_p 0.9
# then decode pred_codec.npy back to audio with NanoCodec's .decode(...)
```

## Hardware notes

- Precision is chosen automatically: **bf16 on H100/H200**, **fp16 on V100**.
- Verified end-to-end on a V100 with `torch 2.5.1+cu121`, `transformers 4.46.3`.
  (Avoid `transformers` 5.x here — it pulls a torch too new for the V100 driver.)
- For H100/H200, bump `--hidden_size`, `--*_layers`, and batch size; consider
  `--gradient_checkpointing` for long sequences.
