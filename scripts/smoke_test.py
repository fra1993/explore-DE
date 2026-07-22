"""End-to-end sanity check on synthetic data (no real audio required).

Creates a handful of random WavLM-feature / NanoCodec-token pairs, runs a few
Trainer steps, and does one generation pass -- verifying shapes, the loss path,
teacher forcing, cross-attention, and the KV-cached decoder.

    python scripts/smoke_test.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config import DataConfig, Seq2SeqAudioConfig, SourceSpec, TargetSpec  # noqa: E402
from data import DualStreamCollator, TokenPairDataset  # noqa: E402
from model import Seq2SeqAudioModel  # noqa: E402
from train import LengthGroupedTrainer  # noqa: E402
from transformers import TrainingArguments  # noqa: E402


def make_synthetic(root: str, n: int, source_spec: SourceSpec, target_spec: TargetSpec) -> str:
    rng = np.random.default_rng(0)
    manifest = os.path.join(root, "manifest.jsonl")
    with open(manifest, "w") as mf:
        for i in range(n):
            t_src = int(rng.integers(20, 60))
            t_tgt = int(rng.integers(10, 30))
            t_noisy = int(rng.integers(10, 30))
            feats = rng.standard_normal((t_src, source_spec.feature_dim)).astype(np.float32)
            codes = rng.integers(
                0, target_spec.codebook_size, size=(target_spec.num_codebooks, t_tgt)
            )
            noisy_codes = rng.integers(
                0, target_spec.codebook_size, size=(target_spec.num_codebooks, t_noisy)
            )
            sp = os.path.join(root, f"src{i}.npy")
            tp = os.path.join(root, f"tgt{i}.npy")
            ncp = os.path.join(root, f"ncodec{i}.npy")
            np.save(sp, feats)
            np.save(tp, codes)
            np.save(ncp, noisy_codes)
            mf.write(json.dumps({
                "wavlm_feats": sp,
                "codec_tokens": tp,
                "input_codec_tokens": ncp,
            }) + "\n")
    return manifest


def main() -> None:
    source_spec = SourceSpec(feature_dim=32)
    target_spec = TargetSpec(num_codebooks=4, codebook_size=128)

    with tempfile.TemporaryDirectory() as root:
        manifest = make_synthetic(root, 24, source_spec, target_spec)
        data_cfg = DataConfig(max_source_len=128, max_target_len=256)
        ds = TokenPairDataset(manifest, data_cfg, source_spec, target_spec)

        cfg = Seq2SeqAudioConfig.from_specs(
            source_spec, target_spec,
            hidden_size=128, intermediate_size=256,
            num_attention_heads=4, num_key_value_heads=2,
            encoder_layers=2, decoder_layers=2,
        )
        model = Seq2SeqAudioModel(cfg)
        print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

        collator = DualStreamCollator(
            num_codebooks=target_spec.num_codebooks,
            codebook_size=target_spec.codebook_size,
            bos_id=target_spec.bos_id,
            eos_id=target_spec.eos_id,
        )

        # ---- forward + loss ----
        batch = collator([ds[i] for i in range(4)])
        out = model(**batch)
        assert out.loss is not None and torch.isfinite(out.loss), "bad loss"
        # logits: [B, L, Q, codebook_size + 1]
        assert out.logits.shape[-1] == target_spec.vocab_size
        assert out.logits.shape[-2] == target_spec.num_codebooks
        print(f"forward OK  loss={out.loss.item():.3f}  logits={tuple(out.logits.shape)}")

        # ---- a few Trainer steps (with length-grouped batching) ----
        lengths = ds.compute_source_lengths()
        assert len(lengths) == len(ds)
        args = TrainingArguments(
            output_dir=os.path.join(root, "run"),
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            max_steps=5,
            learning_rate=1e-3,
            logging_steps=1,
            report_to=[],
            remove_unused_columns=False,
            group_by_length=True,
            fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        )
        trainer = LengthGroupedTrainer(
            model=model, args=args, train_dataset=ds, eval_dataset=ds,
            data_collator=collator, train_lengths=lengths,
        )
        trainer.train()
        print("trainer steps OK (group_by_length)")

        # ---- evaluation (group_by_length must NOT crash the eval sampler) ----
        eval_metrics = trainer.evaluate()
        assert "eval_loss" in eval_metrics, eval_metrics
        print(f"evaluate OK  eval_loss={eval_metrics['eval_loss']:.3f}")

        # ---- generation (KV cache path, parallel per-frame) ----
        frames, lengths = model.generate(
            batch["encoder_features"].to(model.device),
            attention_mask=batch["attention_mask"].to(model.device),
            encoder_codec=batch["encoder_codec"].to(model.device),
            max_new_tokens=32,
            do_sample=True,
            top_p=0.9,
        )
        assert frames.shape[0] == 4 and frames.shape[-1] == target_spec.num_codebooks
        assert lengths.shape[0] == 4
        print(f"generate OK  frames={tuple(frames.shape)}  lengths={lengths.tolist()}")

        # ---- length-conditioned generation (bounded to the input length) ----
        want = torch.tensor([7, 12, 3, 20], device=model.device)
        frames_lc, lengths_lc = model.generate(
            batch["encoder_features"].to(model.device),
            attention_mask=batch["attention_mask"].to(model.device),
            encoder_codec=batch["encoder_codec"].to(model.device),
            target_lengths=want,
            max_new_tokens=64,
        )
        assert torch.equal(lengths_lc, want), (lengths_lc, want)
        assert frames_lc.shape[1] == int(want.max())
        # everything past each sequence's requested length must be zero-filled
        for i, n in enumerate(want.tolist()):
            assert bool((frames_lc[i, n:] == 0).all())
        print(f"length-conditioned generate OK  lengths={lengths_lc.tolist()}")

        # ---- save / load round-trip ----
        save_dir = os.path.join(root, "saved")
        model.save_pretrained(save_dir)
        cfg.save_pretrained(save_dir)
        reloaded = Seq2SeqAudioModel.from_pretrained(save_dir)
        out2 = reloaded(**batch)
        assert torch.isfinite(out2.loss)
        print("save/load OK")

        # ---- checkpoint save + resume (mirrors train.py --resume_from_checkpoint) ----
        def make_trainer(mdl, out_dir, max_steps, save_steps):
            targs = TrainingArguments(
                output_dir=out_dir,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=4,
                max_steps=max_steps,
                save_strategy="steps",
                save_steps=save_steps,
                learning_rate=1e-3,
                logging_steps=1,
                report_to=[],
                remove_unused_columns=False,
                group_by_length=True,
                fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
                bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            )
            return LengthGroupedTrainer(
                model=mdl, args=targs, train_dataset=ds, eval_dataset=ds,
                data_collator=collator, train_lengths=lengths,
            )

        ckpt_dir = os.path.join(root, "ckpt_run")
        make_trainer(Seq2SeqAudioModel(cfg), ckpt_dir, max_steps=4, save_steps=2).train()
        checkpoints = sorted(
            (d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint-")),
            key=lambda d: int(d.split("-")[-1]),
        )
        assert checkpoints, f"no checkpoint written in {ckpt_dir}"
        latest = os.path.join(ckpt_dir, checkpoints[-1])
        # the exact files HF needs to restore weights / optimizer / schedule / step
        for req in ("trainer_state.json", "optimizer.pt", "scheduler.pt"):
            assert os.path.exists(os.path.join(latest, req)), f"missing {req} in {latest}"
        with open(os.path.join(latest, "trainer_state.json")) as f:
            saved_step = json.load(f)["global_step"]
        print(f"checkpoint save OK  {checkpoints} (global_step={saved_step})")

        # resume from an explicit checkpoint path (RESUME=<path>)
        t2 = make_trainer(Seq2SeqAudioModel(cfg), ckpt_dir, max_steps=6, save_steps=2)
        t2.train(resume_from_checkpoint=latest)
        assert t2.state.global_step == 6, t2.state.global_step
        print(f"resume (explicit path) OK  -> global_step={t2.state.global_step}")

        # resume from the latest checkpoint automatically (bare RESUME=1)
        t3 = make_trainer(Seq2SeqAudioModel(cfg), ckpt_dir, max_steps=8, save_steps=2)
        t3.train(resume_from_checkpoint=True)
        assert t3.state.global_step == 8, t3.state.global_step
        print(f"resume (auto latest) OK  -> global_step={t3.state.global_step}")

        # a bogus checkpoint path must fail loudly (the error seen in the wild)
        bogus = os.path.join(ckpt_dir, "checkpoint-999999")
        try:
            make_trainer(Seq2SeqAudioModel(cfg), ckpt_dir, max_steps=10, save_steps=2)\
                .train(resume_from_checkpoint=bogus)
            raise AssertionError("expected ValueError for a missing checkpoint")
        except ValueError:
            print("resume (missing checkpoint) correctly raised ValueError")

    print("\nALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
