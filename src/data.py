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
from vocab import add_target_specials, flatten_codec


def _build_extractors(wavlm_model, wavlm_layer, nano_codec_model, device):
    """Create the (heavy) WavLM + NanoCodec extractors. Imported lazily so the
    audio/model deps load only inside the worker that actually extracts."""
    from features import NanoCodecExtractor, WavLMFeatureExtractor

    src = WavLMFeatureExtractor(
        layer=wavlm_layer, device=device, model_name=wavlm_model
    )
    tgt = NanoCodecExtractor(model_name=nano_codec_model, device=device)
    return src, tgt


def _tokens_to_example(src_feats, tgt_codes, source_spec, target_spec, cfg) -> dict:
    """Turn raw (features, codec-codes) into the ``{encoder_features, labels}``
    training dict: truncate source, flatten codec codebooks, add BOS/EOS."""
    src = np.asarray(src_feats, dtype=np.float32)[: cfg.max_source_len]
    flat = flatten_codec(tgt_codes, target_spec)
    flat = flat[: cfg.max_target_len - 2]
    target_ids = add_target_specials(flat, target_spec)
    return {
        "encoder_features": torch.from_numpy(src),
        "labels": torch.from_numpy(target_ids.astype(np.int64)),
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
        return _tokens_to_example(
            src, tgt, self.source_spec, self.target_spec, self.cfg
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
            return None, None
        import hashlib

        key = hashlib.md5(f"{noisy}||{target}".encode()).hexdigest()
        return (
            os.path.join(self.cache_dir, f"{key}.src.npy"),
            os.path.join(self.cache_dir, f"{key}.tgt.npy"),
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

        src_cache, tgt_cache = self._cache_paths(noisy, target)
        if src_cache and os.path.exists(src_cache) and os.path.exists(tgt_cache):
            src = np.load(src_cache)
            tgt = np.load(tgt_cache)
        else:
            src_extractor, tgt_extractor = self._extractors()
            src = src_extractor(noisy)     # [T_src, D]
            tgt = tgt_extractor(target)    # [Q, T_tgt]
            if src_cache:
                np.save(src_cache, src.astype(np.float32))
                np.save(tgt_cache, tgt.astype(np.int64))

        return _tokens_to_example(
            src, tgt, self.source_spec, self.target_spec, self.cfg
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

        return _tokens_to_example(
            src_feats, tgt_codes, self.source_spec, self.target_spec, self.cfg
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
    decoder inputs by right-shifting the target (teacher forcing).

    The encoder stream is a continuous WavLM feature tensor ``[T, D]``; it is
    zero-padded to the batch max and accompanied by a padding mask.

    ``labels`` are the target stream *without* BOS (predict token t+1);
    ``decoder_input_ids`` are the same stream *with* BOS prepended, so that
    ``decoder_input_ids[t]`` predicts ``labels[t]``.  Padding positions in the
    labels are set to ``-100`` to be ignored by the loss.
    """

    target_pad_id: int
    target_bos_id: int

    def __call__(self, features: list[dict]) -> dict:
        feat_dim = features[0]["encoder_features"].shape[-1]
        src_lens = [f["encoder_features"].shape[0] for f in features]
        # Target sequence stored as [BOS, ...codes..., EOS]. Teacher forcing:
        #   decoder_input_ids = [BOS, ...codes...]           (drop EOS)
        #   labels            = [...codes..., EOS]            (drop BOS)
        tgt_seqs = [f["labels"] for f in features]
        dec_in = [s[:-1] for s in tgt_seqs]
        lab = [s[1:] for s in tgt_seqs]

        max_src = max(src_lens)
        max_tgt = max(s.numel() for s in dec_in)
        b = len(features)

        encoder_features = torch.zeros((b, max_src, feat_dim), dtype=torch.float32)
        attention_mask = torch.zeros((b, max_src), dtype=torch.long)
        decoder_input_ids = torch.full((b, max_tgt), self.target_pad_id, dtype=torch.long)
        decoder_attention_mask = torch.zeros((b, max_tgt), dtype=torch.long)
        labels = torch.full((b, max_tgt), -100, dtype=torch.long)

        for i, f in enumerate(features):
            s = f["encoder_features"]
            encoder_features[i, : s.shape[0]] = s
            attention_mask[i, : s.shape[0]] = 1

            di = dec_in[i]
            decoder_input_ids[i, : di.numel()] = di
            decoder_attention_mask[i, : di.numel()] = 1
            labels[i, : lab[i].numel()] = lab[i]

        return {
            "encoder_features": encoder_features,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }
