"""Low-pass filters used for band-limiting corruptions.

Reimplements the reference ``tools.dsp.lowpass`` filter bank with scipy only
(no sox/torchaudio needed):

* IIR designs -- ``butter``, ``cheby1``, ``ellip``, ``bessel`` -- applied
  zero-phase with ``filtfilt``;
* STFT brick-wall -- ``stft_hard`` (bins above cutoff zeroed) and ``stft``
  (cosine roll-off around the cutoff for a softer transition).

All functions take/return 1-D float32 numpy arrays and never raise on edge
cases (they fall back to the input if the filter cannot be applied).
"""

from __future__ import annotations

import numpy as np

FILTER_TYPES = ["cheby1", "ellip", "bessel", "stft_hard", "stft", "butter"]


def _iir_lowpass(sig: np.ndarray, highcut: float, fs: int, order: int, _type: str) -> np.ndarray:
    from scipy.signal import bessel, butter, cheby1, ellip, sosfiltfilt

    nyq = fs / 2.0
    wn = min(highcut, nyq * 0.999) / nyq
    if wn <= 0:
        return sig
    # Second-order-sections (SOS) form: numerically stable for high-order
    # cheby1/ellip designs, where the (b, a) transfer function can overflow.
    if _type == "butter":
        sos = butter(order, wn, btype="low", output="sos")
    elif _type == "cheby1":
        sos = cheby1(order, 0.1, wn, btype="low", output="sos")       # 0.1 dB ripple
    elif _type == "ellip":
        sos = ellip(order, 0.1, 60.0, wn, btype="low", output="sos")  # 0.1 dB / 60 dB
    elif _type == "bessel":
        sos = bessel(order, wn, btype="low", norm="phase", output="sos")
    else:
        return sig
    padlen = 3 * (2 * len(sos) + 1)
    if sig.shape[0] <= padlen:
        return sig
    try:
        out = sosfiltfilt(sos, sig).astype(np.float32)
    except Exception:
        return sig
    if not np.all(np.isfinite(out)):  # unstable design -> keep the input
        return sig
    return out


def _stft_lowpass(sig: np.ndarray, highcut: float, fs: int, hard: bool,
                  n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    from scipy.signal import istft, stft

    if sig.shape[0] < n_fft:
        return sig
    f, _, Z = stft(sig, fs=fs, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    mask = np.ones_like(f)
    if hard:
        mask[f > highcut] = 0.0
    else:
        # Cosine roll-off over a band just below the cutoff for a soft edge.
        trans = max(highcut * 0.1, 1.0)  # 10% transition band
        lo = highcut - trans
        ramp = np.clip((highcut - f) / (highcut - lo + 1e-9), 0.0, 1.0)
        mask = 0.5 - 0.5 * np.cos(np.pi * ramp)  # smoothstep-ish 0..1
        mask[f <= lo] = 1.0
        mask[f > highcut] = 0.0
    Z = Z * mask[:, None]
    import warnings
    with warnings.catch_warnings():
        # Masking makes Z non-invertible in the strict NOLA sense; the
        # overlap-add reconstruction is still what we want for band-limiting.
        warnings.filterwarnings("ignore", message="NOLA condition failed")
        _, out = istft(Z, fs=fs, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    out = np.asarray(out, dtype=np.float32)
    # istft length may differ by a few samples; match the input length.
    if out.shape[0] < sig.shape[0]:
        out = np.pad(out, (0, sig.shape[0] - out.shape[0]))
    return out[: sig.shape[0]]


def lowpass(sig: np.ndarray, highcut: float, fs: int, order: int = 5,
            _type: str = "butter") -> np.ndarray:
    """Low-pass ``sig`` at ``highcut`` Hz using the named filter design."""
    sig = np.asarray(sig, dtype=np.float32)
    if _type in ("stft", "stft_hard"):
        return _stft_lowpass(sig, highcut, fs, hard=(_type == "stft_hard"))
    return _iir_lowpass(sig, highcut, fs, order, _type)
