"""Offline feature extraction: noisy speech -> continuous WavLM features,
clean/target speech -> NanoCodec tokens.  Produces ``.npy`` files + a JSONL
manifest consumed by ``data.TokenPairDataset``.

The two model-specific extractors live in ``features.py`` (shared with the
online path).  Point them at your WavLM / NanoCodec checkpoints, then:

    python src/extract_features.py \
        --pairs pairs.tsv \
        --out_dir feats \
        --manifest data/train.jsonl

``pairs.tsv`` is tab-separated: ``<noisy_wav_path>\t<target_wav_path>`` per line.
The encoder input is derived from the *noisy* audio; the decoder target from the
*target* (e.g. clean) audio.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from features import NanoCodecExtractor, WavLMFeatureExtractor


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True, help="TSV: noisy_wav <tab> target_wav")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--wavlm_layer", type=int, default=6)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest)), exist_ok=True)

    src_extractor = WavLMFeatureExtractor(layer=args.wavlm_layer, device=args.device)
    tgt_extractor = NanoCodecExtractor(device=args.device)

    with open(args.pairs) as f, open(args.manifest, "w") as mf:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            noisy_wav, target_wav = line.split("\t")

            feats = src_extractor(noisy_wav)          # [T_src, D]
            codes = tgt_extractor(target_wav)         # [Q, T_tgt]
            noisy_codes = tgt_extractor(noisy_wav)    # [Q, T_c] NanoCodec of noisy

            src_path = os.path.join(args.out_dir, f"utt{i:07d}.wavlm.npy")
            tgt_path = os.path.join(args.out_dir, f"utt{i:07d}.codec.npy")
            ncodec_path = os.path.join(args.out_dir, f"utt{i:07d}.input_codec.npy")
            np.save(src_path, feats.astype(np.float32))
            np.save(tgt_path, codes)
            np.save(ncodec_path, noisy_codes)

            mf.write(json.dumps({
                "wavlm_feats": src_path,
                "codec_tokens": tgt_path,
                "input_codec_tokens": ncodec_path,
            }) + "\n")
            if i % 100 == 0:
                print(f"processed {i} pairs")

    print(f"Manifest written to {args.manifest}")


if __name__ == "__main__":
    main()
