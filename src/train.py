"""Train the WavLM -> NanoCodec seq2seq model with the HF Trainer.

Multi-GPU (your 8x V100 or the H100/H200 nodes) works out of the box via
``accelerate``/``torchrun``:

    # single node, all visible GPUs
    torchrun --nproc_per_node=8 src/train.py --output_dir runs/exp1

    # or via accelerate
    accelerate launch src/train.py --output_dir runs/exp1

Precision is chosen automatically: bf16 on H100/H200 (Ampere+), fp16 on V100.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from transformers import Trainer, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import has_length

from config import DataConfig, Seq2SeqAudioConfig, SourceSpec, TargetSpec
from data import AudioPairDataset, DegradedPairDataset, DualStreamCollator, TokenPairDataset
from model import Seq2SeqAudioModel


# When resuming, HF's Trainer loads the saved RNG state with
# ``torch.load(..., weights_only=True)``. That state contains a numpy array
# (numpy RandomState), whose unpickling globals are blocked by torch>=2.4 under
# weights_only=True -> resume crashes with an UnpicklingError. We fully trust our
# own checkpoints, so allowlist the numpy globals needed to restore RNG state.
def _allowlist_numpy_rng_globals() -> None:
    add = getattr(torch.serialization, "add_safe_globals", None)
    if add is None:  # older torch without the allowlist API
        return
    globals_to_allow = [np.ndarray, np.dtype]
    try:
        globals_to_allow.append(np.core.multiarray._reconstruct)
    except AttributeError:
        pass
    try:  # numpy>=1.25 exposes concrete dtype classes here
        globals_to_allow.append(np.dtypes.UInt32DType)
    except AttributeError:
        pass
    try:
        add(globals_to_allow)
    except Exception:
        pass


_allowlist_numpy_rng_globals()


# Architecture hyper-parameters that a --model_config preset may set. Anything
# passed explicitly on the command line overrides the preset; anything left
# unset falls back to these defaults (the original ~75M "small" model).
MODEL_DIM_DEFAULTS = {
    "hidden_size": 512,
    "intermediate_size": 2048,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": None,
    "encoder_layers": 8,
    "decoder_layers": 8,
    "max_source_positions": 4096,
    "max_target_positions": 8192,
}


def resolve_model_dims(args: argparse.Namespace) -> dict:
    """Merge model dims from (1) a --model_config JSON preset and (2) explicit
    CLI flags, with CLI taking precedence. Unspecified keys use the defaults."""
    preset: dict = {}
    if args.model_config:
        with open(args.model_config) as f:
            preset = json.load(f)
        # Ignore comment/metadata keys (e.g. "_comment").
        preset = {k: v for k, v in preset.items() if not k.startswith("_")}
        unknown = set(preset) - set(MODEL_DIM_DEFAULTS)
        if unknown:
            raise ValueError(
                f"--model_config {args.model_config} has unknown keys: {sorted(unknown)}; "
                f"allowed: {sorted(MODEL_DIM_DEFAULTS)}"
            )
    dims = {}
    for key, default in MODEL_DIM_DEFAULTS.items():
        cli_val = getattr(args, key)  # None unless the flag was given
        dims[key] = cli_val if cli_val is not None else preset.get(key, default)
    return dims


# NanoCodec variant layout. Switching the codec model also changes the RVQ depth
# (num_codebooks), the per-codebook size and the sample rate, which together
# define the decoder vocabulary -- so they must move as a set. A --codec_config
# preset bundles them; individual CLI flags still override single keys.
CODEC_DEFAULTS = {
    "nano_codec_model": "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps",
    "num_codebooks": 4,
    "codebook_size": 4096,
    "codec_sr": 22050,
}


def resolve_codec(args: argparse.Namespace) -> dict:
    """Merge codec settings from a --codec_config JSON preset and explicit CLI
    flags (CLI wins). Unspecified keys fall back to the 0.6kbps defaults."""
    preset: dict = {}
    if args.codec_config:
        with open(args.codec_config) as f:
            preset = json.load(f)
        preset = {k: v for k, v in preset.items() if not k.startswith("_")}
        unknown = set(preset) - set(CODEC_DEFAULTS)
        if unknown:
            raise ValueError(
                f"--codec_config {args.codec_config} has unknown keys: {sorted(unknown)}; "
                f"allowed: {sorted(CODEC_DEFAULTS)}"
            )
    codec = {}
    for key, default in CODEC_DEFAULTS.items():
        cli_val = getattr(args, key)  # None unless the flag was given
        codec[key] = cli_val if cli_val is not None else preset.get(key, default)
    return codec


class LengthGroupedTrainer(Trainer):
    """Trainer that buckets samples of similar (source) length together to cut
    padding waste. Lengths are precomputed from the dataset and injected here
    because the base Trainer only auto-derives them for ``datasets.Dataset``."""

    def __init__(self, *args, train_lengths=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_lengths = train_lengths

    def _get_train_sampler(self, *args, **kwargs):
        if (
            self._train_lengths is not None
            and getattr(self.args, "group_by_length", False)
            and self.train_dataset is not None
            and has_length(self.train_dataset)
        ):
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=self.train_dataset,
                lengths=self._train_lengths,
                model_input_name="encoder_features",
            )
        return super()._get_train_sampler(*args, **kwargs)

    def _get_eval_sampler(self, eval_dataset):
        # ``group_by_length`` makes the base Trainer build a LengthGroupedSampler
        # for eval too, which auto-infers lengths from an ``input_ids`` key our
        # dataset items don't have (crash at first eval). Length-grouping brings
        # no benefit at eval, so always use a plain sequential order here.
        if eval_dataset is not None and has_length(eval_dataset):
            from torch.utils.data import SequentialSampler

            return SequentialSampler(eval_dataset)
        return None


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train WavLM->NanoCodec seq2seq model")
    # data
    p.add_argument("--train_manifest", default="data/train.jsonl")
    p.add_argument("--valid_manifest", default="data/valid.jsonl")
    # 8 s utterances: WavLM 50 Hz -> ~400 units; NanoCodec 12.5 fps x 4 -> ~400 tokens.
    p.add_argument("--max_source_len", type=int, default=512,
                   help="encoder truncation length (units)")
    p.add_argument("--max_target_len", type=int, default=512,
                   help="decoder truncation length (codec frames; each frame = "
                        "num_codebooks parallel codes)")
    # token spaces
    p.add_argument("--wavlm_feature_dim", type=int, default=1024,
                   help="WavLM hidden size fed to the encoder (wavlm-large=1024)")
    # NanoCodec layout: load a bundle from --codec_config (see configs/codec_*.json)
    # or override individual keys below. Defaults are None so "unset" is
    # distinguishable from an explicit flag; real fallbacks live in CODEC_DEFAULTS.
    p.add_argument("--codec_config", default=None,
                   help="JSON preset bundling the NanoCodec model + RVQ layout "
                        "(see configs/codec_*.json). CLI codec flags override it.")
    p.add_argument("--num_codebooks", type=int, default=None, help="NanoCodec RVQ depth")
    p.add_argument("--codebook_size", type=int, default=None)
    # model architecture: load a size preset from --model_config, or override any
    # single dimension on the command line (CLI wins over the preset file).
    p.add_argument("--model_config", default=None,
                   help="JSON preset of transformer dims (see configs/model_*.json). "
                        "CLI dim flags below override individual keys.")
    # Defaults are None so we can tell "unset" from "explicitly set"; the real
    # fallbacks live in MODEL_DIM_DEFAULTS.
    p.add_argument("--hidden_size", type=int, default=None)
    p.add_argument("--intermediate_size", type=int, default=None)
    p.add_argument("--num_attention_heads", type=int, default=None)
    p.add_argument("--num_key_value_heads", type=int, default=None)
    p.add_argument("--head_dim", type=int, default=None,
                   help="per-head dim (defaults to hidden_size // num_attention_heads)")
    p.add_argument("--encoder_layers", type=int, default=None)
    p.add_argument("--decoder_layers", type=int, default=None)
    p.add_argument("--max_source_positions", type=int, default=None)
    p.add_argument("--max_target_positions", type=int, default=None)
    p.add_argument("--gradient_checkpointing", action="store_true")
    # optimisation
    p.add_argument("--output_dir", default="runs/exp1")
    p.add_argument("--per_device_train_batch_size", type=int, default=32)
    p.add_argument("--per_device_eval_batch_size", type=int, default=32)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=1500)
    p.add_argument("--num_train_epochs", type=float, default=12)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--save_steps", type=int, default=1000)
    p.add_argument("--eval_steps", type=int, default=1000)
    p.add_argument("--group_by_length", action="store_true",
                   help="bucket similar-length utterances to reduce padding")
    p.add_argument("--resume_from_checkpoint", nargs="?", const=True, default=None,
                   help="resume training. Bare flag resumes the latest checkpoint in "
                        "--output_dir; pass a path to resume a specific checkpoint dir.")
    p.add_argument("--dataloader_num_workers", type=int, default=4)
    # online (on-the-fly) feature extraction from raw wav pairs
    p.add_argument("--online", action="store_true",
                   help="extract WavLM/NanoCodec tokens on the fly from wav pairs")
    p.add_argument("--noisy_key", default="noisy_wav",
                   help="[online] manifest key holding the noisy wav path")
    p.add_argument("--target_wav_key", default="target_wav",
                   help="[online] manifest key holding the target wav path")
    p.add_argument("--wavlm_model", default="microsoft/wavlm-large")
    p.add_argument("--wavlm_layer", type=int, default=6)
    p.add_argument("--nano_codec_model",
                   default=None,
                   help="NanoCodec HF model id (overrides --codec_config)")
    p.add_argument("--extract_device", default="cuda",
                   help="[online] device for the extractor models")
    p.add_argument("--feature_cache_dir", default=None,
                   help="[online] cache extracted tokens here (fast epoch 2+)")
    # on-the-fly degradation (clean -> synthesised noisy) feature extraction
    p.add_argument("--degrade", action="store_true",
                   help="synthesise noisy input from clean audio each epoch")
    p.add_argument("--clean_list", default=None,
                   help="[degrade] text file of clean wav paths (train)")
    p.add_argument("--valid_clean_list", default=None,
                   help="[degrade] text file of clean wav paths (valid)")
    p.add_argument("--noise_list", default=None,
                   help="[degrade] text file of noise wav paths")
    p.add_argument("--rir_list", default=None,
                   help="[degrade] optional text file of RIR wav paths (reverb)")
    p.add_argument("--clip_seconds", type=float, default=8.0,
                   help="[degrade] random-crop clean audio to this many seconds")
    p.add_argument("--codec_sr", type=int, default=None)
    p.add_argument("--process_sr", type=int, default=48000,
                   help="[degrade] rate at which corruptions are applied")
    p.add_argument("--wavlm_sr", type=int, default=16000,
                   help="[degrade] resample rate before WavLM")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_argparser().parse_args()

    codec = resolve_codec(args)
    source_spec = SourceSpec(feature_dim=args.wavlm_feature_dim)
    target_spec = TargetSpec(
        num_codebooks=codec["num_codebooks"], codebook_size=codec["codebook_size"]
    )
    data_cfg = DataConfig(
        train_manifest=args.train_manifest,
        valid_manifest=args.valid_manifest,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
    )

    dims = resolve_model_dims(args)
    model_cfg = Seq2SeqAudioConfig.from_specs(
        source_spec,
        target_spec,
        **dims,
    )
    model = Seq2SeqAudioModel(model_cfg)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.1f}M")

    if args.online:
        extra = dict(
            noisy_key=args.noisy_key,
            target_key=args.target_wav_key,
            wavlm_model=args.wavlm_model,
            wavlm_layer=args.wavlm_layer,
            nano_codec_model=codec["nano_codec_model"],
            extract_device=args.extract_device,
            cache_dir=args.feature_cache_dir,
        )
        train_ds = AudioPairDataset(args.train_manifest, data_cfg, source_spec, target_spec, **extra)
        eval_ds = AudioPairDataset(args.valid_manifest, data_cfg, source_spec, target_spec, **extra)
        # CUDA models cannot be shared across forked workers; keep it single-process.
        num_workers = 0 if args.extract_device.startswith("cuda") else args.dataloader_num_workers
        if args.extract_device.startswith("cuda") and args.dataloader_num_workers != 0:
            print("[online] extract_device=cuda -> forcing dataloader_num_workers=0")
    elif args.degrade:
        if not (args.clean_list and args.valid_clean_list and args.noise_list):
            raise ValueError("--degrade requires --clean_list, --valid_clean_list, --noise_list")
        extra = dict(
            rir_list_path=args.rir_list,
            clip_seconds=args.clip_seconds,
            codec_sr=codec["codec_sr"],
            process_sr=args.process_sr,
            wavlm_sr=args.wavlm_sr,
            wavlm_model=args.wavlm_model,
            wavlm_layer=args.wavlm_layer,
            nano_codec_model=codec["nano_codec_model"],
            extract_device=args.extract_device,
            seed=args.seed,
        )
        train_ds = DegradedPairDataset(
            args.clean_list, args.noise_list, data_cfg, source_spec, target_spec, **extra)
        eval_ds = DegradedPairDataset(
            args.valid_clean_list, args.noise_list, data_cfg, source_spec, target_spec, **extra)
        num_workers = 0 if args.extract_device.startswith("cuda") else args.dataloader_num_workers
        if args.extract_device.startswith("cuda") and args.dataloader_num_workers != 0:
            print("[degrade] extract_device=cuda -> forcing dataloader_num_workers=0")
    else:
        train_ds = TokenPairDataset(args.train_manifest, data_cfg, source_spec, target_spec)
        eval_ds = TokenPairDataset(args.valid_manifest, data_cfg, source_spec, target_spec)
        num_workers = args.dataloader_num_workers

    collator = DualStreamCollator(
        num_codebooks=target_spec.num_codebooks,
        codebook_size=target_spec.codebook_size,
        bos_id=target_spec.bos_id,
        eos_id=target_spec.eos_id,
    )

    # bf16 only on GPUs with NATIVE support (Ampere+, i.e. compute capability
    # >= 8.0: H100/H200/A100). Newer torch reports bf16 as "supported" on Volta
    # (V100) via slow emulation, so gate on the hardware capability directly and
    # fall back to fp16 there.
    use_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        dataloader_num_workers=num_workers,
        report_to=["tensorboard"],
        remove_unused_columns=False,  # our collator consumes raw dataset dicts
        label_names=["labels"],
        group_by_length=args.group_by_length,
        seed=args.seed,
        ddp_find_unused_parameters=False,
    )

    train_lengths = train_ds.compute_source_lengths() if args.group_by_length else None

    trainer = LengthGroupedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        train_lengths=train_lengths,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    model_cfg.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
