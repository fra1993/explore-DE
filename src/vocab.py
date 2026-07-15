"""Token-space helpers: flatten / unflatten NanoCodec codebooks and add specials.

The decoder models a *single* flat stream.  A NanoCodec frame is ``Q`` integers
(one per codebook).  We map codebook ``q``'s code ``c`` to the global id
``c + q * codebook_size`` so every codebook occupies a disjoint id range and the
model can distinguish them.  Special tokens (PAD/BOS/EOS) live above all
codebook ranges.
"""

from __future__ import annotations

import numpy as np

from config import TargetSpec


# --------------------------------------------------------------------------- #
#  Target (NanoCodec) <-> flat stream
# --------------------------------------------------------------------------- #
def flatten_codec(codes: np.ndarray, spec: TargetSpec) -> np.ndarray:
    """``codes``: int array of shape ``[Q, T]`` (codebook-major) or ``[T]``.

    Returns a 1-D int64 array of length ``Q * T`` interleaved by frame:
    ``[f0_q0, f0_q1, ..., f0_q{Q-1}, f1_q0, ...]``.
    """
    codes = np.asarray(codes)
    if codes.ndim == 1:
        codes = codes[None, :]  # single codebook -> [1, T]
    q, t = codes.shape
    if q != spec.num_codebooks:
        raise ValueError(
            f"expected {spec.num_codebooks} codebooks, got array with shape {codes.shape}"
        )
    offsets = (np.arange(q, dtype=np.int64) * spec.codebook_size)[:, None]  # [Q, 1]
    shifted = codes.astype(np.int64) + offsets                             # [Q, T]
    flat = shifted.T.reshape(-1)                                           # frame-major
    return flat


def unflatten_codec(flat: np.ndarray, spec: TargetSpec) -> np.ndarray:
    """Inverse of :func:`flatten_codec`.

    Drops any trailing tokens that do not complete a full frame (e.g. an EOS or
    truncation) and strips special ids.  Returns ``[Q, T]``.
    """
    flat = np.asarray(flat, dtype=np.int64)
    # Keep only real code tokens (below the special-id region).
    flat = flat[flat < spec.num_codes]
    q = spec.num_codebooks
    usable = (len(flat) // q) * q
    flat = flat[:usable].reshape(-1, q).T          # [Q, T]
    offsets = (np.arange(q, dtype=np.int64) * spec.codebook_size)[:, None]
    return flat - offsets


def add_target_specials(flat: np.ndarray, spec: TargetSpec) -> np.ndarray:
    """Prepend BOS and append EOS to a flattened target stream."""
    flat = np.asarray(flat, dtype=np.int64)
    return np.concatenate(
        [[spec.bos_id], flat, [spec.eos_id]]
    ).astype(np.int64)
