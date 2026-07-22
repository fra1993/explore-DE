"""Configuration objects for the WavLM -> NanoCodec seq2seq model.

* The **encoder** consumes *continuous* WavLM features extracted from noisy
  speech (a float tensor ``[T, feature_dim]``); a linear projection maps them to
  the model hidden size.
* The **decoder** predicts NanoCodec (NVIDIA) codec tokens autoregressively
  over *frames*, with the codebooks of each frame predicted in parallel.

NanoCodec is a residual codec: each acoustic frame is described by
``num_codebooks`` integers (one per codebook), each in ``[0, codebook_size)``.
The codebooks within a frame are conditionally independent, so the decoder
models one frame per step and emits all ``Q`` codes in parallel through ``Q``
output heads (see ``vocab.py`` for the frame <-> code helpers).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from transformers import PretrainedConfig


# --------------------------------------------------------------------------- #
#  Source (WavLM) feature space
# --------------------------------------------------------------------------- #
@dataclass
class SourceSpec:
    """Description of the continuous WavLM feature stream (encoder input).

    The encoder ingests raw WavLM hidden states (no k-means quantisation), so
    the only thing it needs to know is their dimensionality.
    """

    feature_dim: int = 1024  # WavLM-large hidden size


# --------------------------------------------------------------------------- #
#  Target (NanoCodec) token space
# --------------------------------------------------------------------------- #
@dataclass
class TargetSpec:
    """Description of the NanoCodec vocabulary for *parallel* (per-timestep)
    decoding.

    A NanoCodec frame is ``Q = num_codebooks`` codes, each in ``[0, S)`` with
    ``S = codebook_size``.  The codebooks of a frame are conditionally
    independent (see the NanoCodec paper), so the decoder is autoregressive only
    over *frames*: at each step it predicts all ``Q`` codes in parallel via
    ``Q`` separate output heads.

    Each per-codebook stream reuses one extra index above the real codes:
    * in the **decoder-input** embeddings, index ``S`` marks the BOS frame;
    * in the **output** heads, index ``S`` marks EOS.

    Input and output projections are separate, so the shared index is
    unambiguous.
    """

    num_codebooks: int = 4      # NanoCodec RVQ depth (0.6kbps/12.5fps -> 4)
    codebook_size: int = 4096   # entries per codebook (12 bits)

    @property
    def bos_id(self) -> int:
        # decoder-input BOS marker (per codebook)
        return self.codebook_size

    @property
    def eos_id(self) -> int:
        # output-head EOS class (per codebook)
        return self.codebook_size

    @property
    def pad_id(self) -> int:
        # decoder-input padding index (masked out; any real code works)
        return 0

    @property
    def vocab_size(self) -> int:
        # per-codebook logits: real codes + 1 shared special (BOS in / EOS out)
        return self.codebook_size + 1


# --------------------------------------------------------------------------- #
#  Model configuration (HF-compatible so save/load & Trainer work cleanly)
# --------------------------------------------------------------------------- #
class Seq2SeqAudioConfig(PretrainedConfig):
    """Gemma2-style encoder-decoder configuration.

    Mirrors the important Gemma2 hyper-parameters (RoPE, GQA, GeGLU, the
    four-norm "sandwich" block, embedding scaling) but adds decoder
    cross-attention so the decoder can actually read the encoder output.
    """

    model_type = "seq2seq_audio"
    is_composition = False

    def __init__(
        self,
        # ---- source features / target vocab ----
        source_feature_dim: int = 1024,       # WavLM-large hidden size (encoder input)
        target_vocab_size: int = 4097,        # per-codebook logits: codebook_size + 1
        decoder_start_token_id: int = 4096,   # per-codebook BOS marker (= codebook_size)
        pad_token_id: int = 0,                # decoder-input pad (masked; any real code)
        eos_token_id: int = 4096,             # per-codebook EOS class (= codebook_size)
        # ---- codec layout (needed to un-flatten at inference) ----
        num_codebooks: int = 4,
        codebook_size: int = 4096,
        # ---- shared transformer dims ----
        hidden_size: int = 512,
        intermediate_size: int = 2048,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int | None = None,
        # ---- depth ----
        encoder_layers: int = 8,
        decoder_layers: int = 8,
        # ---- regularisation / misc ----
        max_source_positions: int = 4096,
        max_target_positions: int = 8192,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        attn_logit_softcapping: float | None = None,
        final_logit_softcapping: float | None = None,
        query_pre_attn_scalar: float | None = None,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        self.source_feature_dim = source_feature_dim
        self.target_vocab_size = target_vocab_size
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads

        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers

        self.max_source_positions = max_source_positions
        self.max_target_positions = max_target_positions
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.attn_logit_softcapping = attn_logit_softcapping
        self.final_logit_softcapping = final_logit_softcapping
        self.query_pre_attn_scalar = (
            query_pre_attn_scalar if query_pre_attn_scalar is not None else self.head_dim
        )
        self.initializer_range = initializer_range

        # HF generation plumbing keys (kept on the target/decoder vocabulary).
        kwargs.pop("is_encoder_decoder", None)
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            decoder_start_token_id=decoder_start_token_id,
            tie_word_embeddings=tie_word_embeddings,
            is_encoder_decoder=True,
            **kwargs,
        )

    # Convenience builder from the two token-space specs.
    @classmethod
    def from_specs(
        cls,
        source: SourceSpec,
        target: TargetSpec,
        **kwargs,
    ) -> "Seq2SeqAudioConfig":
        return cls(
            source_feature_dim=source.feature_dim,
            target_vocab_size=target.vocab_size,
            decoder_start_token_id=target.bos_id,
            pad_token_id=target.pad_id,
            eos_token_id=target.eos_id,
            num_codebooks=target.num_codebooks,
            codebook_size=target.codebook_size,
            **kwargs,
        )


@dataclass
class DataConfig:
    """Where the pre-extracted token files live."""

    train_manifest: str = "data/train.jsonl"
    valid_manifest: str = "data/valid.jsonl"
    # Keys inside each manifest line that point at the source/target arrays.
    source_key: str = "wavlm_feats"
    target_key: str = "codec_tokens"
    # Noisy-input NanoCodec tokens fed (alongside WavLM) to the encoder.
    input_codec_key: str = "input_codec_tokens"
    # 8 s @ WavLM 50 Hz -> ~400 frames; leave headroom -> 512.
    max_source_len: int = 512   # WavLM feature frames per example (post-truncation)
    # 8 s @ NanoCodec 12.5 fps * 4 codebooks -> ~400 tokens (+BOS/EOS) -> 512.
    max_target_len: int = 512   # flattened codec tokens per example
