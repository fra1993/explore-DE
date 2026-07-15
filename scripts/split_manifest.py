"""Split a manifest (or a pairs.tsv) into train/valid by line, reproducibly.

    # split an existing manifest
    python scripts/split_manifest.py --input data/all.jsonl \
        --train data/train.jsonl --valid data/valid.jsonl --valid_frac 0.02

    # or split a pairs.tsv before extraction
    python scripts/split_manifest.py --input pairs.tsv \
        --train pairs_train.tsv --valid pairs_valid.tsv --valid_frac 0.02
"""

from __future__ import annotations

import argparse
import os
import random


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="manifest .jsonl or pairs .tsv")
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--valid_frac", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.input) as f:
        lines = [ln for ln in f if ln.strip()]

    rng = random.Random(args.seed)
    rng.shuffle(lines)

    n_valid = max(1, int(len(lines) * args.valid_frac)) if len(lines) > 1 else 0
    valid_lines = lines[:n_valid]
    train_lines = lines[n_valid:]

    for path in (args.train, args.valid):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)

    with open(args.train, "w") as f:
        f.writelines(train_lines)
    with open(args.valid, "w") as f:
        f.writelines(valid_lines)

    print(f"train: {len(train_lines)} -> {args.train}")
    print(f"valid: {len(valid_lines)} -> {args.valid}")


if __name__ == "__main__":
    main()
