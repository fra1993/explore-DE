"""On-the-fly audio degradation, a full port of the reference ``AudioDataset``.

Given a clean waveform at the processing rate (default 48 kHz), randomly applies
the corruption chain and returns a *noisy* waveform at the same rate.  The
dataset then resamples the result down to the WavLM rate (16 kHz).

Corruptions (each fires with its own probability):

* **reverb**      -- convolution with a random RIR, energy-matched to clean;
* **resample_v0** -- a mild low-pass (3-7 kHz) emulating the sox lowpass pass;
* **resample**    -- band-limiting with a random filter from the full bank
                     (cheby1 / ellip / bessel / butter / stft / stft_hard),
                     cutoff in ``low_pass_range/2``, random order, with an
                     optional STFT second pass -- applied to both audio and,
                     sometimes, the noise before mixing;
* **noise**       -- additive noise at a random SNR;
* **clipping**    -- hard amplitude clipping.

Because every call re-randomises the chain, this path deliberately does not
cache its output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dsp import FILTER_TYPES, lowpass


@dataclass
class DegradeConfig:
    sr: int = 48000  # processing sample rate (corruptions run here)
    # per-artifact probabilities (defaults match the reference)
    p_reverb: float = 0.2
    p_resample_v0: float = 0.3
    p_resample: float = 1.0
    p_noise: float = 0.9
    p_clipping: float = 0.2
    # ranges
    snr_db: tuple[float, float] = (-5.0, 20.0)
    low_pass_range_v0: tuple[float, float] = (3000.0, 7000.0)
    low_pass_range: tuple[float, float] = (1500.0, 48000.0)  # cutoff drawn from /2
    filter_order: tuple[int, int] = (2, 10)
    clip_threshold: tuple[float, float] = (0.1, 0.5)
    filter_types: list[str] = field(default_factory=lambda: list(FILTER_TYPES))
    early_reverb_ms: float | None = None  # e.g. 50.0 to keep only early reflections


class Degrader:
    """Callable that turns a clean waveform (at ``cfg.sr``) into a degraded one.

    ``noise_paths`` / ``rir_paths`` are lists of wav files. They are loaded and
    resampled lazily to ``cfg.sr``. Robust to occasional unreadable files.
    """

    def __init__(
        self,
        noise_paths: list[str],
        rir_paths: list[str] | None = None,
        cfg: DegradeConfig | None = None,
        seed: int | None = None,
    ):
        self.noise_paths = noise_paths
        self.rir_paths = rir_paths or []
        self.cfg = cfg or DegradeConfig()
        self.rng = np.random.default_rng(seed)

    # ---- io helpers -------------------------------------------------------
    def _load(self, path: str) -> np.ndarray:
        from features import load_audio  # guarded (soundfile/librosa) import

        return load_audio(path, self.cfg.sr)

    def _random_noise(self, length: int) -> np.ndarray:
        for _ in range(8):
            path = self.noise_paths[self.rng.integers(len(self.noise_paths))]
            try:
                noise = self._load(path)
            except Exception:
                continue
            if noise.size == 0:
                continue
            # Tile until at least `length`, then random-crop.
            while noise.shape[0] < length:
                noise = np.concatenate([noise, noise])
            start = int(self.rng.integers(0, noise.shape[0] - length + 1))
            return noise[start : start + length]
        return np.zeros(length, dtype=np.float32)

    def _random_rir(self) -> np.ndarray | None:
        if not self.rir_paths:
            return None
        for _ in range(8):
            path = self.rir_paths[self.rng.integers(len(self.rir_paths))]
            try:
                rir = self._load(path)
            except Exception:
                continue
            norm = np.linalg.norm(rir)
            if norm > 0:
                return (rir / norm).astype(np.float32)
        return None

    # ---- artifacts --------------------------------------------------------
    @staticmethod
    def _match_energy(ref: np.ndarray, sig: np.ndarray) -> np.ndarray:
        ref_e = float(np.sum(ref ** 2))
        sig_e = float(np.sum(sig ** 2)) + 1e-12
        return sig * np.sqrt(ref_e / sig_e)

    def _add_reverb(self, clean: np.ndarray) -> np.ndarray:
        rir = self._random_rir()
        if rir is None:
            return clean
        if self.cfg.early_reverb_ms is not None:
            keep = int(self.cfg.early_reverb_ms / 1000.0 * self.cfg.sr)
            rir = rir.copy()
            rir[keep:] = 0.0
        wet = np.convolve(clean, rir)[: clean.shape[0]]
        return self._match_energy(clean, wet).astype(np.float32)

    def _lowpass_v0(self, sig: np.ndarray) -> np.ndarray:
        cutoff = float(self.rng.uniform(*self.cfg.low_pass_range_v0))
        return lowpass(sig, highcut=cutoff, fs=self.cfg.sr, order=4, _type="butter")

    def _add_noise(self, clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
        clean_e = float(np.sum(clean ** 2))
        noise_e = float(np.sum(noise ** 2)) + 1e-12
        scale = np.sqrt(clean_e / noise_e / (10.0 ** (snr_db / 10.0)))
        return (clean + scale * noise).astype(np.float32)

    # ---- entry point ------------------------------------------------------
    def __call__(self, clean: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        rng = self.rng
        audio = np.asarray(clean, dtype=np.float32).copy()
        length = audio.shape[0]

        # 1) reverb
        if self.rir_paths and rng.random() < cfg.p_reverb:
            audio = self._add_reverb(audio)

        # 2) mild lowpass (sox-style)
        if rng.random() < cfg.p_resample_v0:
            audio = self._lowpass_v0(audio)

        # Preload noise (may be band-limited with the same params below).
        noise = None
        if self.noise_paths and rng.random() < cfg.p_noise:
            noise = self._random_noise(length)

        # 3) band-limiting with the full filter bank (audio + sometimes noise)
        if rng.random() < cfg.p_resample:
            cutoff = float(rng.uniform(cfg.low_pass_range[0] / 2.0, cfg.low_pass_range[1] / 2.0))
            order = int(rng.integers(cfg.filter_order[0], cfg.filter_order[1] + 1))
            ftype = cfg.filter_types[rng.integers(len(cfg.filter_types))]

            audio = lowpass(audio, highcut=cutoff, fs=cfg.sr, order=order, _type=ftype)
            if int(rng.integers(0, 1000)) % 2 == 0:  # optional STFT clean-up pass
                audio = lowpass(audio, highcut=cutoff, fs=cfg.sr, order=order, _type="stft")

            if noise is not None and int(rng.integers(0, 1000)) % 2 == 0:
                noise = lowpass(noise, highcut=cutoff, fs=cfg.sr, order=order, _type=ftype)
                if int(rng.integers(0, 1000)) % 3 == 0:
                    noise = lowpass(noise, highcut=cutoff, fs=cfg.sr, order=order, _type="stft")

        # 4) additive noise
        if noise is not None:
            snr = float(rng.uniform(*cfg.snr_db))
            audio = self._add_noise(audio, noise, snr)

        # 5) clipping
        if rng.random() < cfg.p_clipping:
            thr = float(0.1 * rng.integers(1, 6))  # 0.1 .. 0.5
            audio = np.clip(audio, -thr, thr).astype(np.float32)

        # Safety net: no corruption stage may emit NaN/Inf (would crash the
        # downstream resampler / feature extractor).
        if not np.all(np.isfinite(audio)):
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        return audio.astype(np.float32)
