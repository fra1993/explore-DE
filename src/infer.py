"""Enhance corrupted speech end-to-end.

    corrupted wav --WavLM--> features --encoder/decoder--> NanoCodec tokens
                  --NanoCodec decoder--> enhanced wav

Usage (audio in, enhanced audio out):

    python src/infer.py --ckpt runs/exp1 --audio noisy.wav --out enhanced.wav \
        [--sample --top_p 0.9 --temperature 0.9]

You can still start from pre-extracted WavLM features instead of raw audio:

    python src/infer.py --ckpt runs/exp1 --wavlm feats/utt.wavlm.npy --out enhanced.wav

and/or dump the intermediate NanoCodec tokens (``[Q, T]`` int array):

    python src/infer.py --ckpt runs/exp1 --audio noisy.wav --out enhanced.wav \
        --save_codes pred_codec.npy
"""

from __future__ import annotations

import argparse

import numpy as np
import soundfile as sf
import torch

from config import Seq2SeqAudioConfig, TargetSpec
from features import NanoCodecExtractor, WavLMFeatureExtractor, load_audio
from model import Seq2SeqAudioModel
from vocab import codes_to_frames, resample_frames_to_length


def _align_noisy_codec(codec, wav, wav_sr, target_len, target_spec):
    """NanoCodec-encode the noisy ``wav`` and nearest-neighbour upsample it to
    ``target_len`` WavLM frames.

    Returns ``(enc_codec, n_codec_frames)`` where ``enc_codec`` is a frame-major
    ``[target_len, Q]`` array (the encoder's codec stream, aligned channel-wise
    with the WavLM stream) and ``n_codec_frames`` is the codec's *native* frame
    count -- i.e. the number of clean frames the (time-aligned) output should
    have, used to bound generation.
    """
    noisy_codes = codec.from_waveform(wav, wav_sr)          # [Q, T_c]
    frames = codes_to_frames(noisy_codes, target_spec)      # [T_c, Q]
    enc_codec = resample_frames_to_length(frames, target_len)  # [target_len, Q]
    return enc_codec, frames.shape[0]


def _generate_codes(model, feats: np.ndarray, enc_codec: np.ndarray,
                    target_len: int, target_spec: TargetSpec, args) -> np.ndarray:
    """WavLM features ``[T, D]`` + aligned noisy codec ``[T, Q]`` -> predicted
    NanoCodec tokens ``[Q, T]``.

    ``target_len`` bounds the AR decoder to the input's (codec-domain) length so
    the enhanced output stays time-aligned with the noisy input.
    """
    encoder_features = torch.from_numpy(feats)[None].to(args.device)
    encoder_codec = torch.from_numpy(enc_codec.astype(np.int64))[None].to(args.device)
    attn = torch.ones(encoder_features.shape[:2], dtype=torch.long, device=args.device)
    frames, lengths = model.generate(
        encoder_features,
        attention_mask=attn,
        encoder_codec=encoder_codec,
        target_lengths=torch.tensor([target_len], device=args.device),
        max_new_tokens=args.max_new_tokens,
        do_sample=args.sample,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    n = int(lengths[0].item())
    codes = frames[0, :n].transpose(0, 1).cpu().numpy()  # [Q, T]
    return codes


def _iter_chunks(n: int, chunk: int, hop: int):
    """Yield ``(start, end)`` sample ranges covering ``[0, n)`` with a fixed hop."""
    start = 0
    while start < n:
        yield start, min(start + chunk, n)
        if start + chunk >= n:
            break
        start += hop


def _crossfade_concat(segments: list[np.ndarray], overlap: int) -> np.ndarray:
    """Concatenate waveform segments with a linear crossfade over ``overlap`` samples."""
    out = None
    for seg in segments:
        seg = np.asarray(seg, dtype=np.float32)
        if out is None:
            out = seg
            continue
        ov = min(overlap, len(out), len(seg))
        if ov > 0:
            fade = np.linspace(1.0, 0.0, ov, dtype=np.float32)
            blended = out[-ov:] * fade + seg[:ov] * (1.0 - fade)
            out = np.concatenate([out[:-ov], blended, seg[ov:]])
        else:
            out = np.concatenate([out, seg])
    return out if out is not None else np.zeros(0, dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Enhance corrupted speech (audio -> audio)")
    p.add_argument("--ckpt", required=True, help="training output dir (config + weights)")
    # source: either raw corrupted audio (preferred) or pre-extracted WavLM features
    p.add_argument("--audio", help="corrupted input wav/flac to enhance")
    p.add_argument("--wavlm", help=".npy of WavLM features [T, D] (skip WavLM extraction)")
    p.add_argument("--input_codec", default=None,
                   help=".npy of noisy NanoCodec tokens [Q, T] for the encoder "
                        "(required with --wavlm; auto-computed from --audio)")
    p.add_argument("--out", required=True, help="output path for the enhanced wav")
    p.add_argument("--save_codes", default=None,
                   help="optional .npy to also dump predicted [Q, T] codec tokens")
    # WavLM / NanoCodec extractor settings (match training)
    p.add_argument("--wavlm_model", default="microsoft/wavlm-large")
    p.add_argument("--wavlm_layer", type=int, default=6)
    # Which NanoCodec to DECODE with -- must match the codec used at training.
    # Provide a preset (configs/codec_*.json) or override the two keys directly.
    p.add_argument("--codec_config", default=None,
                   help="JSON preset with nano_codec_model + codec_sr (configs/codec_*.json)")
    p.add_argument("--nano_codec_model", default=None,
                   help="NanoCodec HF model id (overrides --codec_config)")
    p.add_argument("--codec_sr", type=int, default=None,
                   help="sample rate of the NanoCodec decoder output")
    # decoding
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)
    # chunking (only kicks in for audio longer than --chunk_seconds)
    p.add_argument("--chunk_seconds", type=float, default=0.0,
                   help="split long audio into windows of this length (0 = whole file). "
                        "Only applies to --audio inputs longer than this.")
    p.add_argument("--overlap_seconds", type=float, default=0.5,
                   help="crossfade overlap between consecutive chunks")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if (args.audio is None) == (args.wavlm is None):
        p.error("provide exactly one of --audio (raw wav) or --wavlm (features .npy)")
    if args.wavlm is not None and args.input_codec is None:
        p.error("--wavlm requires --input_codec (noisy NanoCodec tokens [Q, T])")

    # Resolve which NanoCodec to decode with: --codec_config preset, then CLI
    # overrides, then the 0.6kbps defaults.
    codec_model = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps"
    codec_sr = 22050
    if args.codec_config:
        import json
        with open(args.codec_config) as f:
            _preset = json.load(f)
        codec_model = _preset.get("nano_codec_model", codec_model)
        codec_sr = _preset.get("codec_sr", codec_sr)
    if args.nano_codec_model is not None:
        codec_model = args.nano_codec_model
    if args.codec_sr is not None:
        codec_sr = args.codec_sr
    args.codec_sr = codec_sr  # used below for writing/naming the output wav

    config = Seq2SeqAudioConfig.from_pretrained(args.ckpt)
    model = Seq2SeqAudioModel.from_pretrained(args.ckpt, config=config).to(args.device).eval()

    target_spec = TargetSpec(
        num_codebooks=config.num_codebooks,
        codebook_size=config.codebook_size,
    )

    # NanoCodec decoder (built once; reused across chunks).
    codec = NanoCodecExtractor(
        model_name=codec_model, device=args.device, target_sr=codec_sr
    )

    if args.audio is not None:
        wavlm = WavLMFeatureExtractor(
            layer=args.wavlm_layer, device=args.device, model_name=args.wavlm_model
        )
        sr = wavlm.target_sr
        wav = load_audio(args.audio, sr)
        chunk_samples = int(args.chunk_seconds * sr) if args.chunk_seconds > 0 else 0

        if chunk_samples and len(wav) > chunk_samples:
            # Long audio: process overlapping windows, crossfade the outputs.
            overlap_in = int(args.overlap_seconds * sr)
            hop = max(1, chunk_samples - overlap_in)
            wav_segments, codes_segments = [], []
            for i, (s, e) in enumerate(_iter_chunks(len(wav), chunk_samples, hop)):
                feats = wavlm.from_waveform(wav[s:e], sr)
                enc_codec, tgt_len = _align_noisy_codec(
                    codec, wav[s:e], sr, feats.shape[0], target_spec)
                codes_i = _generate_codes(model, feats, enc_codec, tgt_len, target_spec, args)
                codes_segments.append(codes_i)
                wav_segments.append(codec.to_waveform(codes_i))
                print(f"[chunk {i + 1}] {s / sr:.1f}-{e / sr:.1f}s -> {codes_i.shape[1]} frames")
            overlap_out = int(args.overlap_seconds * args.codec_sr)
            enhanced = _crossfade_concat(wav_segments, overlap_out)
            codes = np.concatenate(codes_segments, axis=1)  # for optional --save_codes
        else:
            feats = wavlm.from_waveform(wav, sr)
            enc_codec, tgt_len = _align_noisy_codec(codec, wav, sr, feats.shape[0], target_spec)
            codes = _generate_codes(model, feats, enc_codec, tgt_len, target_spec, args)
            print("Generated codes of shape: ", codes.shape, " dtype=", codes.dtype)
            enhanced = codec.to_waveform(codes)
    else:
        feats = np.load(args.wavlm).astype(np.float32)
        noisy_codes = np.load(args.input_codec)
        frames = codes_to_frames(noisy_codes, target_spec)
        enc_codec = resample_frames_to_length(frames, feats.shape[0])
        codes = _generate_codes(model, feats, enc_codec, frames.shape[0], target_spec, args)
        enhanced = codec.to_waveform(codes)

    if args.save_codes is not None:
        np.save(args.save_codes, codes)
        print(f"Wrote {codes.shape} codec tokens to {args.save_codes}")

    sf.write(args.out, enhanced, args.codec_sr)
    print(f"Wrote {enhanced.shape[0]} samples ({enhanced.shape[0]/args.codec_sr:.2f}s "
          f"@ {args.codec_sr} Hz) to {args.out}")


if __name__ == "__main__":
    main()
