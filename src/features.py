"""Feature extractors shared by offline (``extract_features.py``) and online
(``data.AudioPairDataset``) paths.

* :class:`WavLMFeatureExtractor` -- noisy wav -> continuous WavLM hidden states
  ``[T_src, D]`` (no quantisation; the model projects them internally).
* :class:`NanoCodecExtractor` -- target wav -> NanoCodec tokens ``[Q, T_tgt]``.

Both are heavy (large neural nets) and are therefore created *lazily* by the
online dataset so they live inside each worker/process rather than being pickled.
"""

from __future__ import annotations

import numpy as np


def load_audio(wav_path: str, target_sr: int) -> np.ndarray:
    """Load a wav as mono float32 at ``target_sr`` (resampled if needed)."""
    import soundfile as sf

    wav, sr = sf.read(wav_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return resample_audio(wav.astype(np.float32), sr, target_sr)


def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample an in-memory mono float32 waveform."""
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    import librosa

    return librosa.resample(
        wav.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr
    ).astype(np.float32)



# --------------------------------------------------------------------------- #
#  WavLM continuous features (encoder input)
# --------------------------------------------------------------------------- #
class WavLMFeatureExtractor:
    """Extract continuous WavLM hidden states from a chosen layer.

    Requires: ``transformers`` (WavLM), ``soundfile``, ``librosa``. No k-means /
    quantisation -- the raw ``[T, D]`` features are fed straight to the model,
    which projects them to its hidden size.
    """

    def __init__(self, layer: int = 6, device: str = "cuda",
                 model_name: str = "microsoft/wavlm-large", target_sr: int = 16000):
        import torch
        from transformers import WavLMModel

        self.device = device
        self.layer = layer
        self.target_sr = target_sr
        self.model = WavLMModel.from_pretrained(model_name).to(device).eval()
        self._torch = torch

    def from_waveform(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """Extract features from an in-memory mono waveform (resampled to 16 kHz)."""
        wav = resample_audio(np.asarray(wav, dtype=np.float32), sr, self.target_sr)
        x = self._torch.tensor(wav, device=self.device)[None]
        with self._torch.no_grad():
            out = self.model(x, output_hidden_states=True)
        feats = out.hidden_states[self.layer][0].cpu().numpy()  # [T, D]
        return feats.astype(np.float32)

    def __call__(self, wav_path: str) -> np.ndarray:
        return self.from_waveform(load_audio(wav_path, self.target_sr), self.target_sr)


# --------------------------------------------------------------------------- #
#  NanoCodec tokens (decoder target)
# --------------------------------------------------------------------------- #
class NanoCodecExtractor:
    """Encode audio into NanoCodec RVQ tokens: int array of shape ``[Q, T]``.

    Load NanoCodec from NVIDIA NeMo. The exact class/API depends on your NeMo
    version; the pattern is::

        from nemo.collections.tts.models import AudioCodecModel
        codec = AudioCodecModel.from_pretrained("nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps")
        tokens, tokens_len = codec.encode(audio=wav, audio_len=length)  # [B, Q, T]

    Adjust ``target_sr`` to the codec's expected sample rate (22 kHz here).
    """

    def __init__(self, model_name: str = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps",
                 device: str = "cuda", target_sr: int = 22050):
        import torch
        from nemo.collections.tts.models import AudioCodecModel

        self.device = device
        self.target_sr = target_sr
        self.codec = AudioCodecModel.from_pretrained(model_name).to(device).eval()
        self._torch = torch

    def from_waveform(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """Encode an in-memory mono waveform (resampled to the codec sr)."""
        wav = resample_audio(np.asarray(wav, dtype=np.float32), sr, self.target_sr)
        audio = self._torch.tensor(wav, device=self.device)[None]
        length = self._torch.tensor([audio.shape[-1]], device=self.device)
        with self._torch.no_grad():
            tokens, _ = self.codec.encode(audio=audio, audio_len=length)  # [1, Q, T]  
            
            # a,b = self.codec.encode_audio(audio=audio, audio_len=length)
            # print(a.shape, b.shape)   
            # # c = self.codec.quantize(encoded=a, encoded_len=b)
            # # c = self.codec.vector_quantizer.encode(inputs=a, input_len=b)
            # inputs_grouped = a.chunk(8, dim=1)
            # indices = []
            # for in_group, fsq_group in zip(inputs_grouped, self.codec.vector_quantizer.fsqs):
            #     tmp = fsq_group.inputs_to_codes(inputs=in_group, input_len=b)
            #     print(fsq_group.codes_to_nonnegative(codes=tmp).shape)
            #     # print(fsq_group.codes_to_indices(codes=tmp).shape)
            #     # exit()
            #     indices_group = fsq_group.encode(inputs=in_group, input_len=b)
            #     codes_nonnegative = (indices_group // fsq_group.dim_base_index) % fsq_group.num_levels
            #     # print("fsq_group.dim_base_index: ", fsq_group.dim_base_index, "fsq_group.num_levels: ", fsq_group.num_levels)
            #     print("Indicies_group: ", indices_group.shape, "in_groups: ",  in_group.shape, "codes_nonnegative", codes_nonnegative.shape)
            #     print((indices_group // fsq_group.dim_base_index).shape)
            #     indices.append(indices_group)

            # # concatenate along the codebook dimension
            # import torch
            # indices = torch.cat(indices, dim=0)

            # print(indices == tokens[0])
            
            # print(self.codec.cfg.vector_quantizer)       
        return tokens[0].cpu().numpy().astype(np.int64)  # [Q, T]

    def to_waveform(self, codes: np.ndarray) -> np.ndarray:
        """Decode NanoCodec RVQ tokens ``[Q, T]`` back to a mono waveform.

        Returns a 1-D float32 array at ``self.target_sr``.
        """
        codes = np.asarray(codes, dtype=np.int64)
        tokens = self._torch.tensor(codes, device=self.device)[None]  # [1, Q, T]
        length = self._torch.tensor([tokens.shape[-1]], device=self.device)
        with self._torch.no_grad():
            audio, audio_len = self.codec.decode(tokens=tokens, tokens_len=length)
        n = int(audio_len[0].item())
        return audio[0, :n].cpu().numpy().astype(np.float32)

    def __call__(self, wav_path: str) -> np.ndarray:
        return self.from_waveform(load_audio(wav_path, self.target_sr), self.target_sr)

if __name__ == "__main__":

    # Test NanoCodec round-trip (encode -> decode) on a sample wav.
    import soundfile as sf
    import sys

    if len(sys.argv) > 1:
        wav_path = sys.argv[1]
        extractor = NanoCodecExtractor(model_name="nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps")
        codes = extractor(wav_path)
        print(f"NanoCodec tokens: {codes.shape} dtype={codes.dtype}")
        recon = extractor.to_waveform(codes)
        print(f"Reconstructed waveform: {recon.shape} dtype={recon.dtype}")
        sf.write("reconstructed.wav", recon, extractor.target_sr)

        wavLM_extractor = WavLMFeatureExtractor(layer=6)
        feats = wavLM_extractor(wav_path)
        print(f"WavLM features: {feats.shape} dtype={feats.dtype}")