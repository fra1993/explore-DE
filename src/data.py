"""Dataset + collator for pre-extracted WavLM features / NanoCodec token streams.

Each manifest is a JSONL file; one JSON object per line, e.g.::

    {"wavlm_feats": "feats/utt001.wavlm.npy", "codec_tokens": "feats/utt001.codec.npy"}

* ``wavlm_feats``  -> ``.npy`` float array, shape ``[T_src, D]`` (WavLM features).
* ``codec_tokens`` -> ``.npy`` int array, shape ``[Q, T_tgt]`` (NanoCodec RVQ)
  or ``[T_tgt]`` for a single codebook.

Paths may be absolute or relative to the manifest's directory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from config import DataConfig, SourceSpec, TargetSpec
from vocab import codes_to_frames, resample_frames_to_length


def _build_extractors(wavlm_model, wavlm_layer, nano_codec_model, device):
    """Create the (heavy) WavLM + NanoCodec extractors. Imported lazily so the
    audio/model deps load only inside the worker that actually extracts."""
    from features import NanoCodecExtractor, WavLMFeatureExtractor

    src = WavLMFeatureExtractor(
        layer=wavlm_layer, device=device, model_name=wavlm_model
    )
    tgt = NanoCodecExtractor(model_name=nano_codec_model, device=device)
    return src, tgt


def _tokens_to_example(src_feats, tgt_codes, noisy_codes, source_spec, target_spec, cfg) -> dict:
    """Turn raw (features, target codec-codes, noisy codec-codes) into the
    ``{encoder_features, encoder_codec, target_codes}`` training dict.

    * ``src_feats``   -> continuous WavLM features ``[T_src, D]`` (encoder input).
    * ``noisy_codes`` -> NanoCodec of the *same noisy* audio ``[Q, T_c]``; it is
      nearest-neighbour upsampled to the (higher) WavLM frame rate so it aligns
      channel-wise with the WavLM stream, then fed to the encoder alongside it.
    * ``tgt_codes``   -> NanoCodec of the *clean* audio ``[Q, T_tgt]`` (decoder
      target), turned into a frame-major ``[T, Q]`` array. BOS/EOS are added
      later by the collator.

    One decoder position is reserved for the trailing EOS frame, so the target
    codec frames are capped at ``max_target_len - 1``.
    """
    src_full = np.asarray(src_feats, dtype=np.float32)
    # Align the noisy codec to the (full) WavLM length, THEN truncate both
    # together so the two encoder streams stay frame-aligned after capping.
    enc_codec = codes_to_frames(noisy_codes, target_spec)               # [T_c, Q]
    enc_codec = resample_frames_to_length(enc_codec, src_full.shape[0])  # [T_src, Q]
    src = src_full[: cfg.max_source_len]
    enc_codec = enc_codec[: cfg.max_source_len]

    frames = codes_to_frames(tgt_codes, target_spec)      # [T, Q]
    frames = frames[: cfg.max_target_len - 1]
    return {
        "encoder_features": torch.from_numpy(src),
        "encoder_codec": torch.from_numpy(enc_codec.astype(np.int64)),  # [T_src, Q]
        "target_codes": torch.from_numpy(frames.astype(np.int64)),  # [T, Q]
    }



class TokenPairDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        data_cfg: DataConfig,
        source_spec: SourceSpec,
        target_spec: TargetSpec,
    ):
        self.cfg = data_cfg
        self.source_spec = source_spec
        self.target_spec = target_spec
        self.root = os.path.dirname(os.path.abspath(manifest_path))
        with open(manifest_path) as f:
            self.items = [json.loads(line) for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.root, path)

    def compute_source_lengths(self, cache: bool = True) -> list[int]:
        """Cheaply read each source ``.npy`` header (memory-mapped, no data load)
        to get its unit count, used for length-bucketed batching.

        Lengths are capped at ``max_source_len`` (the actual padded length) and
        cached to a sidecar ``.srclen.npy`` next to the manifest so subsequent
        runs are instant.
        """
        cache_path = os.path.join(self.root, ".srclen.npy")
        if cache and os.path.exists(cache_path):
            cached = np.load(cache_path)
            if len(cached) == len(self.items):
                return cached.tolist()

        lengths = []
        for item in self.items:
            arr = np.load(self._resolve(item[self.cfg.source_key]), mmap_mode="r")
            n = int(arr.shape[0])  # source is [T_src, D]
            lengths.append(min(n, self.cfg.max_source_len))
        if cache:
            try:
                np.save(cache_path, np.asarray(lengths, dtype=np.int64))
            except OSError:
                pass
        return lengths

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        src = np.load(self._resolve(item[self.cfg.source_key]))
        tgt = np.load(self._resolve(item[self.cfg.target_key]))
        noisy_codec = np.load(self._resolve(item[self.cfg.input_codec_key]))
        return _tokens_to_example(
            src, tgt, noisy_codec, self.source_spec, self.target_spec, self.cfg
        )


class AudioPairDataset(Dataset):
    """Online (on-the-fly) feature extraction from raw wav pairs.

    Manifest is JSONL with wav paths, e.g.::

        {"noisy_wav": "noisy/utt001.wav", "target_wav": "clean/utt001.wav"}

    On each ``__getitem__`` the noisy wav is turned into WavLM units and the
    target wav into NanoCodec tokens.  The heavy extractor models are created
    **lazily on first access inside each worker/process** (never pickled), so
    ``DataLoader`` workers each hold their own copy.

    Because these models are GPU-bound and CUDA does not fork cleanly, prefer
    ``dataloader_num_workers=0`` when ``extract_device="cuda"`` (the training
    script enforces this).  An optional on-disk ``cache_dir`` stores extracted
    ``.npy`` tokens keyed by wav-path hash, so the second epoch onwards is as
    fast as the pre-extracted path.
    """

    def __init__(
        self,
        manifest_path: str,
        data_cfg: DataConfig,
        source_spec: SourceSpec,
        target_spec: TargetSpec,
        noisy_key: str = "noisy_wav",
        target_key: str = "target_wav",
        wavlm_model: str = "microsoft/wavlm-large",
        wavlm_layer: int = 6,
        nano_codec_model: str = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps",
        extract_device: str = "cuda",
        cache_dir: str | None = None,
    ):
        self.cfg = data_cfg
        self.source_spec = source_spec
        self.target_spec = target_spec
        self.root = os.path.dirname(os.path.abspath(manifest_path))
        self.noisy_key = noisy_key
        self.target_key = target_key

        self.wavlm_model = wavlm_model
        self.wavlm_layer = wavlm_layer
        self.nano_codec_model = nano_codec_model
        self.extract_device = extract_device
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        with open(manifest_path) as f:
            self.items = [json.loads(line) for line in f if line.strip()]

        # Lazily created inside the worker process (see _extractors()).
        self._src_extractor = None
        self._tgt_extractor = None

    def __len__(self) -> int:
        return len(self.items)

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.root, path)

    def _extractors(self):
        if self._src_extractor is None:
            self._src_extractor, self._tgt_extractor = _build_extractors(
                self.wavlm_model, self.wavlm_layer,
                self.nano_codec_model, self.extract_device,
            )
        return self._src_extractor, self._tgt_extractor

    def _cache_paths(self, noisy: str, target: str):
        if not self.cache_dir:
            return None, None, None
        import hashlib

        key = hashlib.md5(f"{noisy}||{target}".encode()).hexdigest()
        return (
            os.path.join(self.cache_dir, f"{key}.src.npy"),
            os.path.join(self.cache_dir, f"{key}.tgt.npy"),
            os.path.join(self.cache_dir, f"{key}.ncodec.npy"),
        )

    def compute_source_lengths(self, cache: bool = True) -> list[int]:
        """Estimate source (unit) length from each noisy wav's *duration* using
        only the audio header (no decoding), for length-bucketed batching.

        WavLM runs at 50 Hz, so ``units ~= duration_seconds * 50``.  Cached to a
        ``.srclen.npy`` sidecar next to the manifest.
        """
        import soundfile as sf

        cache_path = os.path.join(self.root, ".audio_srclen.npy")
        if cache and os.path.exists(cache_path):
            cached = np.load(cache_path)
            if len(cached) == len(self.items):
                return cached.tolist()

        lengths = []
        for item in self.items:
            info = sf.info(self._resolve(item[self.noisy_key]))
            n_units = int(round(info.frames / info.samplerate * 50))
            lengths.append(min(max(n_units, 1), self.cfg.max_source_len))
        if cache:
            try:
                np.save(cache_path, np.asarray(lengths, dtype=np.int64))
            except OSError:
                pass
        return lengths

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        noisy = self._resolve(item[self.noisy_key])
        target = self._resolve(item[self.target_key])

        src_cache, tgt_cache, ncodec_cache = self._cache_paths(noisy, target)
        if (
            src_cache
            and os.path.exists(src_cache)
            and os.path.exists(tgt_cache)
            and os.path.exists(ncodec_cache)
        ):
            src = np.load(src_cache)
            tgt = np.load(tgt_cache)
            noisy_codec = np.load(ncodec_cache)
        else:
            src_extractor, tgt_extractor = self._extractors()
            src = src_extractor(noisy)     # [T_src, D]
            tgt = tgt_extractor(target)    # [Q, T_tgt]
            noisy_codec = tgt_extractor(noisy)  # [Q, T_c] NanoCodec of noisy
            if src_cache:
                np.save(src_cache, src.astype(np.float32))
                np.save(tgt_cache, tgt.astype(np.int64))
                np.save(ncodec_cache, noisy_codec.astype(np.int64))

        return _tokens_to_example(
            src, tgt, noisy_codec, self.source_spec, self.target_spec, self.cfg
        )


class DegradedPairDataset(Dataset):
    """On-the-fly degradation: clean wav -> synthesised noisy wav -> WavLM units
    (encoder input); the clean wav -> NanoCodec tokens (decoder target).

    Adapted from the reference ``AudioDataset``: each epoch re-degrades the clean
    audio with a random chain of reverb / band-limiting / noise / clipping, so
    the noisy input differs every epoch.  That randomness is the point, so there
    is deliberately **no caching** here.

    Inputs (plain text files, one path per line -- or JSONL with ``clean_key``):

    * ``clean_list_path``  -- clean wav paths.
    * ``noise_list_path``  -- noise wav paths.
    * ``rir_list_path``    -- optional RIR wav paths (reverb).

    The clean audio is loaded at the codec sample rate, optionally cropped to
    ``clip_seconds``, encoded to NanoCodec tokens, and (resampled to the degrade
    rate) degraded then passed through WavLM. Extractors and the degrader are
    created lazily inside the worker/process.
    """

    def __init__(
        self,
        clean_list_path: str,
        noise_list_path: str,
        data_cfg: DataConfig,
        source_spec: SourceSpec,
        target_spec: TargetSpec,
        rir_list_path: str | None = None,
        degrade_cfg=None,
        clean_key: str = "clean_wav",
        clip_seconds: float | None = None,
        codec_sr: int = 22050,
        process_sr: int = 48000,
        wavlm_sr: int = 16000,
        wavlm_model: str = "microsoft/wavlm-large",
        wavlm_layer: int = 6,
        nano_codec_model: str = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps",
        extract_device: str = "cuda",
        seed: int = 0,
    ):
        self.cfg = data_cfg
        self.source_spec = source_spec
        self.target_spec = target_spec
        self.root = os.path.dirname(os.path.abspath(clean_list_path))
        self.clean_key = clean_key
        self.clip_seconds = clip_seconds
        self.codec_sr = codec_sr
        self.process_sr = process_sr
        self.wavlm_sr = wavlm_sr

        self.wavlm_model = wavlm_model
        self.wavlm_layer = wavlm_layer
        self.nano_codec_model = nano_codec_model
        self.extract_device = extract_device
        self.seed = seed

        self.clean_paths = _read_path_list(clean_list_path, clean_key)
        self.noise_paths = _read_path_list(noise_list_path)
        self.rir_paths = _read_path_list(rir_list_path) if rir_list_path else []

        from augment import DegradeConfig

        self.degrade_cfg = degrade_cfg or DegradeConfig(sr=process_sr)

        self._src_extractor = None
        self._tgt_extractor = None
        self._degrader = None

    def __len__(self) -> int:
        return len(self.clean_paths)

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.root, path)

    def _lazy(self):
        if self._src_extractor is None:
            self._src_extractor, self._tgt_extractor = _build_extractors(
                self.wavlm_model, self.wavlm_layer,
                self.nano_codec_model, self.extract_device,
            )
        if self._degrader is None:
            from augment import Degrader

            # Distinct seed per worker so workers don't degrade identically.
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._degrader = Degrader(
                self.noise_paths, self.rir_paths, cfg=self.degrade_cfg,
                seed=self.seed + wid,
            )
        return self._src_extractor, self._tgt_extractor, self._degrader

    def compute_source_lengths(self, cache: bool = True) -> list[int]:
        """Estimate source unit length from clean audio duration (WavLM 50 Hz)."""
        import soundfile as sf

        cache_path = os.path.join(self.root, ".degrade_srclen.npy")
        if cache and os.path.exists(cache_path):
            cached = np.load(cache_path)
            if len(cached) == len(self.clean_paths):
                return cached.tolist()

        lengths = []
        for path in self.clean_paths:
            info = sf.info(self._resolve(path))
            dur = info.frames / info.samplerate
            if self.clip_seconds is not None:
                dur = min(dur, self.clip_seconds)
            lengths.append(min(max(int(round(dur * 50)), 1), self.cfg.max_source_len))
        if cache:
            try:
                np.save(cache_path, np.asarray(lengths, dtype=np.int64))
            except OSError:
                pass
        return lengths

    def __getitem__(self, idx: int) -> dict:
        from features import load_audio, resample_audio

        src_extractor, tgt_extractor, degrader = self._lazy()
        # Load at the (high) processing rate for degradation.
        clean = load_audio(self._resolve(self.clean_paths[idx]), self.process_sr)

        # Optional random crop to a fixed length.
        if self.clip_seconds is not None:
            clip_len = int(self.clip_seconds * self.process_sr)
            if clean.shape[0] > clip_len:
                start = int(np.random.randint(0, clean.shape[0] - clip_len + 1))
                clean = clean[start : start + clip_len]

        # Target tokens from *clean* audio at the codec rate.
        clean_codec = resample_audio(clean, self.process_sr, self.codec_sr)
        tgt_codes = tgt_extractor.from_waveform(clean_codec, self.codec_sr)  # [Q, T]

        # Encoder input: corrupt at the high rate, THEN resample to WavLM rate.
        noisy = degrader(clean)
        noisy_wavlm = resample_audio(noisy, self.process_sr, self.wavlm_sr)
        src_feats = src_extractor.from_waveform(noisy_wavlm, self.wavlm_sr)  # [T, D]

        # Noisy NanoCodec stream for the encoder: encode the same corrupted
        # audio at the codec rate.
        noisy_codec_wav = resample_audio(noisy, self.process_sr, self.codec_sr)
        noisy_codes = tgt_extractor.from_waveform(noisy_codec_wav, self.codec_sr)  # [Q, T_c]

        return _tokens_to_example(
            src_feats, tgt_codes, noisy_codes, self.source_spec, self.target_spec, self.cfg
        )


def _read_path_list(list_path: str, key: str | None = None) -> list[str]:
    """Read paths from a text file (one per line) or JSONL (using ``key``)."""
    paths = []
    with open(list_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if key is not None and line.startswith("{"):
                paths.append(json.loads(line)[key])
            else:
                paths.append(line)
    return paths


@dataclass
class DualStreamCollator:
    """Pads both streams, builds the encoder attention mask, and derives the
    decoder inputs/labels for *parallel* per-frame decoding.

    The encoder stream is a continuous WavLM feature tensor ``[T, D]`` plus an
    aligned noisy NanoCodec code tensor ``[T, Q]``; both are zero-padded to the
    batch max and share a single padding mask.

    Each target is a frame-major code array ``[T, Q]``.  With teacher forcing the
    decoder reads one frame per step, so for an example of ``T`` frames::

        decoder_input_ids = [BOS, f0, f1, ..., f_{T-1}]   (length T+1)
        labels            = [f0, f1, ..., f_{T-1}, EOS]   (length T+1)

    where BOS/EOS are the per-codebook special index (``codebook_size``) applied
    to every codebook.  ``decoder_input_ids`` and ``labels`` therefore have shape
    ``[B, L, Q]``; padded label positions are ``-100`` (ignored by the loss).
    """

    num_codebooks: int
    codebook_size: int
    bos_id: int
    eos_id: int

    def __call__(self, features: list[dict]) -> dict:
        feat_dim = features[0]["encoder_features"].shape[-1]
        src_lens = [f["encoder_features"].shape[0] for f in features]
        code_frames = [f["target_codes"] for f in features]  # each [Ti, Q]
        tgt_lens = [c.shape[0] for c in code_frames]
        q = self.num_codebooks

        max_src = max(src_lens)
        max_len = max(t + 1 for t in tgt_lens)  # +1 for BOS/EOS
        b = len(features)

        encoder_features = torch.zeros((b, max_src, feat_dim), dtype=torch.float32)
        encoder_codec = torch.zeros((b, max_src, q), dtype=torch.long)
        attention_mask = torch.zeros((b, max_src), dtype=torch.long)
        # Pad decoder inputs with a real code (0); those positions are masked.
        decoder_input_ids = torch.zeros((b, max_len, q), dtype=torch.long)
        decoder_attention_mask = torch.zeros((b, max_len), dtype=torch.long)
        labels = torch.full((b, max_len, q), -100, dtype=torch.long)

        for i, f in enumerate(features):
            s = f["encoder_features"]
            encoder_features[i, : s.shape[0]] = s
            attention_mask[i, : s.shape[0]] = 1
            ec = f["encoder_codec"]          # [T_src, Q], aligned to WavLM
            encoder_codec[i, : ec.shape[0]] = ec

            codes = code_frames[i]           # [Ti, Q]
            ti = codes.shape[0]
            # decoder input: [BOS, f0..f_{Ti-1}]
            decoder_input_ids[i, 0, :] = self.bos_id
            if ti > 0:
                decoder_input_ids[i, 1 : ti + 1, :] = codes
            decoder_attention_mask[i, : ti + 1] = 1
            # labels: [f0..f_{Ti-1}, EOS]
            if ti > 0:
                labels[i, :ti, :] = codes
            labels[i, ti, :] = self.eos_id

        return {
            "encoder_features": encoder_features,
            "encoder_codec": encoder_codec,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }
