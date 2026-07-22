"""Token-space helpers for *parallel* (per-timestep) NanoCodec decoding.

A NanoCodec frame is ``Q`` integers (one per codebook), each in ``[0, S)`` with
``S = codebook_size``.  Because the codebooks within a frame are conditionally
independent, the decoder models one frame per step and predicts all ``Q`` codes
in parallel.  There is therefore no flattening: codes just move between the
codebook-major ``[Q, T]`` layout used by the codec and the frame-major
``[T, Q]`` layout consumed by the decoder.

BOS/EOS are handled per stream by the model and collator (see ``TargetSpec``),
not by rewriting the code ids here.
"""

from __future__ import annotations

import numpy as np

from config import TargetSpec


def codes_to_frames(codes: np.ndarray, spec: TargetSpec) -> np.ndarray:
    """``codes``: int array ``[Q, T]`` (codebook-major) or ``[T]`` (single book).

    Returns a frame-major int64 array ``[T, Q]``.
    """
    codes = np.asarray(codes)
    if codes.ndim == 1:
        codes = codes[None, :]  # single codebook -> [1, T]
    q, _ = codes.shape
    if q != spec.num_codebooks:
        raise ValueError(
            f"expected {spec.num_codebooks} codebooks, got array with shape {codes.shape}"
        )
    return np.ascontiguousarray(codes.T.astype(np.int64))  # [T, Q]


def frames_to_codes(frames: np.ndarray, spec: TargetSpec) -> np.ndarray:
    """Inverse of :func:`codes_to_frames`.

    ``frames``: int array ``[T, Q]``.  Returns codebook-major ``[Q, T]`` with any
    frames containing a special id (``>= codebook_size``) dropped.
    """
    frames = np.asarray(frames, dtype=np.int64)
    if frames.ndim == 1:
        frames = frames[:, None]
    keep = (frames < spec.codebook_size).all(axis=1)
    frames = frames[keep]
    return np.ascontiguousarray(frames.T)  # [Q, T]


def resample_frames_to_length(frames: np.ndarray, target_len: int) -> np.ndarray:
    """Nearest-neighbour resample a frame-major ``[T, Q]`` code array along time
    to ``target_len`` frames.

    Used to match the (lower) NanoCodec frame rate to the (higher) WavLM rate so
    the two encoder streams can be concatenated channel-wise. Nearest-neighbour
    keeps the codes discrete/valid (no fractional codebook indices).
    """
    frames = np.asarray(frames)
    tc = frames.shape[0]
    if target_len <= 0:
        return frames[:0]
    if tc == target_len:
        return frames
    idx = np.floor(np.arange(target_len) * (tc / target_len)).astype(np.int64)
    idx = np.clip(idx, 0, max(tc - 1, 0))
    return frames[idx]
