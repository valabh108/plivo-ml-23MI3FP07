"""Adversarial test: changing future audio must not change any feature."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from eot_features import audio_features, read_prefix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--pause_start", required=True, type=float)
    args = parser.parse_args()

    source = Path(args.wav)
    complete, sr = sf.read(source, dtype="float32", always_2d=True)
    boundary = int(np.floor(args.pause_start * sr))
    changed = complete.copy()
    rng = np.random.default_rng(20260715)
    changed[boundary:] = rng.uniform(-1.0, 1.0, size=changed[boundary:].shape)

    with tempfile.NamedTemporaryFile(suffix=".wav") as temporary:
        sf.write(temporary.name, changed, sr, subtype="FLOAT")
        original_prefix, original_sr = read_prefix(source, args.pause_start)
        changed_prefix, changed_sr = read_prefix(temporary.name, args.pause_start)
        original_features, names = audio_features(original_prefix, original_sr)
        changed_features, changed_names = audio_features(changed_prefix, changed_sr)

    assert names == changed_names
    assert np.array_equal(original_prefix, changed_prefix)
    assert np.array_equal(np.asarray(original_features), np.asarray(changed_features))
    print(
        f"PASS: replaced every sample after {args.pause_start:.3f}s; "
        f"all {len(original_features)} audio features remained exactly identical"
    )


if __name__ == "__main__":
    main()

