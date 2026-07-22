"""Gemma2-style encoder-decoder transformer with decoder cross-attention.

Why not ``transformers.EncoderDecoderModel`` + ``Gemma2``?
    ``EncoderDecoderModel`` requires the decoder to implement cross-attention,
    but ``Gemma2DecoderLayer`` has none -- the encoder output would be silently
    ignored.  This module reimplements the Gemma2 building blocks (RMSNorm with
    the (1 + w) convention, RoPE, grouped-query attention, GeGLU, the four-norm
    "sandwich" block and embedding scaling) and *adds* a cross-attention
    sub-layer to every decoder block so the decoder actually reads the encoder.

The model is a ``PreTrainedModel`` so it works with the HF ``Trainer`` and with
``save_pretrained`` / ``from_pretrained``.  Generation is implemented directly
(KV-cached greedy / top-k / top-p) rather than via ``GenerationMixin`` to keep
the custom cross-attention path simple and version-robust.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import Seq2SeqLMOutput

from config import Seq2SeqAudioConfig



# --------------------------------------------------------------------------- #
#  Primitives
# --------------------------------------------------------------------------- #
class Gemma2RMSNorm(nn.Module):
    """RMSNorm with Gemma's ``(1 + weight)`` scaling, computed in fp32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x * (1.0 + self.weight.float())
        return x.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [T]  ->  cos/sin: [T, head_dim]
        freqs = torch.outer(positions.float(), self.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [B, H, T, D];  cos, sin: [T, D]
    cos = cos[None, None, :, :].to(q.dtype)
    sin = sin[None, None, :, :].to(q.dtype)
    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)
    return q, k


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # [B, n_kv, T, D] -> [B, n_kv * n_rep, T, D]
    if n_rep == 1:
        return x
    b, n_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, t, d).reshape(b, n_kv * n_rep, t, d)


class Attention(nn.Module):
    """Grouped-query attention. Self-attention uses RoPE; cross-attention does
    not (queries and keys live in different position spaces)."""

    def __init__(self, config: Seq2SeqAudioConfig, is_cross: bool = False):
        super().__init__()
        self.is_cross = is_cross
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv
        self.scaling = config.query_pre_attn_scalar ** -0.5
        self.attn_dropout = config.attention_dropout
        self.softcap = config.attn_logit_softcapping

        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_states: Optional[torch.Tensor] = None,     # cross-attn source
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        b, tq, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, tq, self.n_heads, self.head_dim).transpose(1, 2)

        if self.is_cross:
            # Keys/values come from the encoder; cache them once (they never change).
            if past_kv is not None:
                k, v = past_kv
            else:
                tk = kv_states.shape[1]
                k = self.k_proj(kv_states).view(b, tk, self.n_kv, self.head_dim).transpose(1, 2)
                v = self.v_proj(kv_states).view(b, tk, self.n_kv, self.head_dim).transpose(1, 2)
            present = (k, v) if use_cache else None
        else:
            k = self.k_proj(hidden_states).view(b, tq, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(b, tq, self.n_kv, self.head_dim).transpose(1, 2)
            if cos is not None:
                q, k = apply_rotary(q, k, cos, sin)
            if past_kv is not None:
                pk, pv = past_kv
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            present = (k, v) if use_cache else None

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        if self.softcap is not None:
            # Explicit (softcapping is not supported by fused SDPA).
            scores = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
            scores = self.softcap * torch.tanh(scores / self.softcap)
            if attn_mask is not None:
                scores = scores + attn_mask
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            if self.training and self.attn_dropout > 0:
                probs = F.dropout(probs, p=self.attn_dropout)
            out = torch.matmul(probs, v)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout if self.training else 0.0,
                scale=self.scaling,
            )

        out = out.transpose(1, 2).contiguous().view(b, tq, -1)
        return self.o_proj(out), present


class GeGLU(nn.Module):
    def __init__(self, config: Seq2SeqAudioConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


# --------------------------------------------------------------------------- #
#  Blocks (four-norm "sandwich")
# --------------------------------------------------------------------------- #
class EncoderLayer(nn.Module):
    def __init__(self, config: Seq2SeqAudioConfig):
        super().__init__()
        eps = config.rms_norm_eps
        self.self_attn = Attention(config, is_cross=False)
        self.mlp = GeGLU(config)
        self.input_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.post_attn_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.pre_ff_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.post_ff_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x, attn_mask, cos, sin):
        res = x
        x = self.input_ln(x)
        x, _ = self.self_attn(x, attn_mask, cos=cos, sin=sin)
        x = self.post_attn_ln(x)
        x = res + self.dropout(x)

        res = x
        x = self.pre_ff_ln(x)
        x = self.mlp(x)
        x = self.post_ff_ln(x)
        x = res + self.dropout(x)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, config: Seq2SeqAudioConfig):
        super().__init__()
        eps = config.rms_norm_eps
        self.self_attn = Attention(config, is_cross=False)
        self.cross_attn = Attention(config, is_cross=True)
        self.mlp = GeGLU(config)
        self.input_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.post_attn_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.pre_cross_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.post_cross_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.pre_ff_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.post_ff_ln = Gemma2RMSNorm(config.hidden_size, eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        x,
        self_mask,
        cross_mask,
        encoder_states,
        cos,
        sin,
        past_self=None,
        past_cross=None,
        use_cache=False,
    ):
        # Causal self-attention.
        res = x
        x = self.input_ln(x)
        x, present_self = self.self_attn(
            x, self_mask, cos=cos, sin=sin, past_kv=past_self, use_cache=use_cache
        )
        x = self.post_attn_ln(x)
        x = res + self.dropout(x)

        # Cross-attention to the encoder.
        res = x
        x = self.pre_cross_ln(x)
        x, present_cross = self.cross_attn(
            x, cross_mask, kv_states=encoder_states, past_kv=past_cross, use_cache=use_cache
        )
        x = self.post_cross_ln(x)
        x = res + self.dropout(x)

        # Feed-forward.
        res = x
        x = self.pre_ff_ln(x)
        x = self.mlp(x)
        x = self.post_ff_ln(x)
        x = res + self.dropout(x)
        return x, present_self, present_cross


# --------------------------------------------------------------------------- #
#  Full model
# --------------------------------------------------------------------------- #
class Seq2SeqAudioModel(PreTrainedModel):
    config_class = Seq2SeqAudioConfig
    supports_gradient_checkpointing = True
    _no_split_modules = ["EncoderLayer", "DecoderLayer"]

    def __init__(self, config: Seq2SeqAudioConfig):
        super().__init__(config)
        self.config = config
        self.gradient_checkpointing = False
        self.embed_scale = math.sqrt(config.hidden_size)

        self.num_codebooks = config.num_codebooks
        self.codebook_size = config.codebook_size
        # Per-codebook stream size: real codes + 1 shared special (BOS in / EOS out).
        stream_size = config.codebook_size + 1

        # ---- encoder input: WavLM features + noisy NanoCodec tokens ----
        # The encoder consumes two aligned streams of the *noisy* input: the
        # continuous WavLM features and the discrete NanoCodec tokens. Each is
        # projected to the hidden size, concatenated channel-wise, then fused
        # back to the hidden size. WavLM alone discards codec-level acoustic
        # detail, so the codec stream gives the encoder a complementary view.
        self.encoder_in_norm = nn.LayerNorm(config.source_feature_dim)
        self.wavlm_proj = nn.Linear(config.source_feature_dim, config.hidden_size, bias=False)
        self.enc_codec_embed = nn.ModuleList(
            [nn.Embedding(config.codebook_size, config.hidden_size) for _ in range(self.num_codebooks)]
        )
        self.codec_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.encoder_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)

        # The decoder embeds each of the Q codebooks of a frame separately and
        # sums them (the codebooks are conditionally independent); an equal-index
        # special (``codebook_size``) marks the BOS frame on input.
        self.decoder_embed = nn.ModuleList(
            [nn.Embedding(stream_size, config.hidden_size) for _ in range(self.num_codebooks)]
        )

        self.rotary = RotaryEmbedding(config.head_dim, base=config.rope_theta)

        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(config) for _ in range(config.encoder_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(config) for _ in range(config.decoder_layers)]
        )
        self.encoder_norm = Gemma2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.decoder_norm = Gemma2RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Single output projection producing all Q codebooks' logits at once
        # (Koel-TTS style): [B, L, Q * stream_size] -> [B, L, Q, stream_size].
        self.lm_head = nn.Linear(config.hidden_size, self.num_codebooks * stream_size, bias=False)

        self.post_init()

    # ---- embedding accessors (first codebook stands in for HF utilities) ----
    def get_input_embeddings(self):
        return self.decoder_embed[0]

    def set_input_embeddings(self, value):
        self.decoder_embed[0] = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def get_encoder(self):
        return self.encode

    def _embed_frames(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum the per-codebook embeddings of a frame. ``codes``: ``[..., Q]``
        -> ``[..., hidden]`` (scaled by ``sqrt(hidden)``)."""
        x = self.decoder_embed[0](codes[..., 0])
        for q in range(1, self.num_codebooks):
            x = x + self.decoder_embed[q](codes[..., q])
        return x * self.embed_scale

    def _embed_encoder_codec(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum the per-codebook encoder-side embeddings of the noisy codec
        stream. ``codes``: ``[..., Q]`` -> ``[..., hidden]``."""
        c = self.enc_codec_embed[0](codes[..., 0])
        for q in range(1, self.num_codebooks):
            c = c + self.enc_codec_embed[q](codes[..., q])
        return c

    # ---- weight init (HF calls this via post_init) ----
    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    # ---- mask helpers -----------------------------------------------------
    @staticmethod
    def _padding_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # mask: [B, T] (1 keep, 0 pad) -> additive bias [B, 1, 1, T]
        bias = torch.zeros_like(mask, dtype=dtype)
        bias.masked_fill_(mask == 0, torch.finfo(dtype).min)
        return bias[:, None, None, :]

    def _causal_bias(self, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # mask: [B, T] -> [B, 1, T, T] combining causal + padding.
        b, t = mask.shape
        causal = torch.triu(
            torch.full((t, t), torch.finfo(dtype).min, device=mask.device, dtype=dtype),
            diagonal=1,
        )[None, None]
        pad = self._padding_bias(mask, dtype)  # [B,1,1,T]
        return causal + pad

    # ---- encoder ----------------------------------------------------------
    def encode(self, encoder_features, attention_mask, encoder_codec):
        # encoder_features: [B, T, source_feature_dim] (continuous WavLM states)
        # encoder_codec:    [B, T, Q] (noisy NanoCodec tokens, already resampled
        #                   to the WavLM frame rate so the two streams align).
        a = self.wavlm_proj(self.encoder_in_norm(encoder_features))  # [B, T, H]
        c = self.codec_proj(self._embed_encoder_codec(encoder_codec))  # [B, T, H]
        x = self.encoder_proj(torch.cat([a, c], dim=-1))              # [B, T, H]
        pos = torch.arange(encoder_features.shape[1], device=encoder_features.device)
        cos, sin = self.rotary(pos)
        bias = self._padding_bias(attention_mask, x.dtype)  # bidirectional
        for layer in self.encoder_layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, bias, cos, sin, use_reentrant=False)
            else:
                x = layer(x, bias, cos, sin)
        return self.encoder_norm(x)

    # ---- forward (training / teacher forcing) -----------------------------
    def forward(
        self,
        encoder_features=None,
        attention_mask=None,
        encoder_codec=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        encoder_outputs=None,
        labels=None,
        **kwargs,
    ) -> Seq2SeqLMOutput:
        if encoder_outputs is None:
            encoder_outputs = self.encode(encoder_features, attention_mask, encoder_codec)

        # decoder_input_ids: [B, L, Q] frame-major codes (frame 0 = BOS).
        x = self._embed_frames(decoder_input_ids)
        pos = torch.arange(decoder_input_ids.shape[1], device=decoder_input_ids.device)
        cos, sin = self.rotary(pos)

        if decoder_attention_mask is None:
            decoder_attention_mask = torch.ones(
                decoder_input_ids.shape[:2], dtype=torch.long, device=decoder_input_ids.device
            )
        self_mask = self._causal_bias(decoder_attention_mask, x.dtype)
        cross_mask = self._padding_bias(attention_mask, x.dtype)

        for layer in self.decoder_layers:
            if self.gradient_checkpointing and self.training:
                x, _, _ = torch.utils.checkpoint.checkpoint(
                    layer, x, self_mask, cross_mask, encoder_outputs, cos, sin,
                    use_reentrant=False,
                )
            else:
                x, _, _ = layer(x, self_mask, cross_mask, encoder_outputs, cos, sin)

        x = self.decoder_norm(x)
        # Single projection -> per-codebook logits: [B, L, Q, stream_size].
        logits = self.lm_head(x).view(*x.shape[:-1], self.num_codebooks, -1)
        if self.config.final_logit_softcapping is not None:
            cap = self.config.final_logit_softcapping
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            # labels: [B, L, Q]; each codebook is an independent classification.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )

        return Seq2SeqLMOutput(loss=loss, logits=logits)

    # ---- generation (KV-cached, parallel per-frame) -----------------------
    @torch.no_grad()
    def generate(
        self,
        encoder_features,
        attention_mask=None,
        encoder_codec=None,
        target_lengths=None,
        max_new_tokens: int = 2048,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregress over frames, predicting all Q codebooks in parallel.

        Speech enhancement is time-aligned: the clean output has the same
        duration (hence the same number of codec frames) as the noisy input.
        When ``target_lengths`` (a ``[B]`` int tensor of per-sequence frame
        counts, e.g. the noisy audio's own NanoCodec length) is supplied, the
        decoder is run for exactly that many frames per sequence instead of
        relying on a learned EOS -- this stops the AR decoder from drifting to a
        different length and desyncing from the input. Without it, generation
        falls back to stopping on the EOS token (codebook 0 == ``codebook_size``).

        Returns ``(frames, lengths)`` where ``frames`` is ``[B, T, Q]`` of real
        codes (positions past each sequence's length are zero-filled) and
        ``lengths`` is ``[B]`` giving the number of valid frames per sequence.
        """
        self.eval()
        device = encoder_features.device
        b = encoder_features.shape[0]
        q = self.num_codebooks
        s = self.codebook_size          # EOS class index == codebook_size
        if attention_mask is None:
            attention_mask = torch.ones(
                encoder_features.shape[:2], dtype=torch.long, device=device
            )

        # Length conditioning: run a fixed per-sequence frame budget derived from
        # the (encoder-aligned) input rather than trusting EOS to fire on time.
        budget = None
        if target_lengths is not None:
            budget = torch.as_tensor(target_lengths, dtype=torch.long, device=device)
            budget = budget.clamp(min=1, max=max_new_tokens)
            steps = int(budget.max().item())
        else:
            steps = max_new_tokens

        encoder_outputs = self.encode(encoder_features, attention_mask, encoder_codec)
        cross_mask = self._padding_bias(attention_mask, encoder_outputs.dtype)

        # Start every sequence with the BOS frame (index ``codebook_size``).
        cur_frame = torch.full((b, q), s, dtype=torch.long, device=device)
        past_self = [None] * len(self.decoder_layers)
        past_cross = [None] * len(self.decoder_layers)
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        eos_step = torch.full((b,), -1, dtype=torch.long, device=device)

        frames = []
        for step in range(steps):
            x = self._embed_frames(cur_frame)[:, None, :]   # [B, 1, hidden]
            pos = torch.arange(step, step + 1, device=device)
            cos, sin = self.rotary(pos)
            self_mask = None  # single-query step: causal mask is trivial

            for i, layer in enumerate(self.decoder_layers):
                x, ps, pc = layer(
                    x, self_mask, cross_mask, encoder_outputs, cos, sin,
                    past_self=past_self[i], past_cross=past_cross[i], use_cache=True,
                )
                past_self[i], past_cross[i] = ps, pc

            x = self.decoder_norm(x)[:, -1, :]              # [B, hidden]
            logits = self.lm_head(x).view(b, q, -1)         # [B, Q, s+1]
            if self.config.final_logit_softcapping is not None:
                cap = self.config.final_logit_softcapping
                logits = cap * torch.tanh(logits / cap)
            logits = [logits[:, j, :] for j in range(q)]    # per-codebook [B, s+1]

            # Continuing frames use real codes only: restrict every codebook to
            # [0, s) so nothing invalid (an EOS index) is ever fed back.
            next_codes = torch.stack(
                [self._sample(lg[:, :s], do_sample, temperature, top_k, top_p) for lg in logits],
                dim=1,
            )                                               # [B, Q]

            if budget is None:
                # EOS-driven stopping: codebook 0 carries the EOS signal (over
                # the full [0, s] range).
                top0 = self._sample(logits[0], do_sample, temperature, top_k, top_p)
                newly = (~finished) & (top0 == s)
                eos_step[newly] = step
                finished = finished | (top0 == s)

            frames.append(next_codes)
            cur_frame = next_codes
            if budget is None and bool(finished.all()):
                break

        frames = torch.stack(frames, dim=1)                 # [B, T, Q]
        t = frames.shape[1]
        if budget is not None:
            lengths = budget.clamp(max=t)
        else:
            lengths = torch.where(eos_step >= 0, eos_step, torch.full_like(eos_step, t))
        valid = torch.arange(t, device=device)[None, :] < lengths[:, None]  # [B, T]
        frames = frames * valid[..., None]
        return frames, lengths

    @staticmethod
    def _sample(logits, do_sample, temperature, top_k, top_p):
        if not do_sample:
            return logits.argmax(dim=-1)
        logits = logits / max(temperature, 1e-6)
        if top_k > 0:
            kth = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = probs > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
