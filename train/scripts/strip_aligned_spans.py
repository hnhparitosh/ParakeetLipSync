"""Copy an aligned dataset with frame-level labels removed (CTC-only).

Used to add noisy corpora (Common Voice) without their MFA pseudo-gold
boundaries. LibriSpeech/other frame-CE corpora keep their spans.

Run:
    uv run --project train python -m train.scripts.strip_aligned_spans \
        --in train/data/cv_aligned_train_ds \
        --out train/data/cv_aligned_train_ctc_ds
"""

from __future__ import annotations

import argparse

from datasets import Sequence, Value, load_from_disk


def main() -> None:
    parser = argparse.ArgumentParser(description="Strip phone_spans from an aligned dataset.")
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ds = load_from_disk(args.inp)
    ds = ds.map(lambda _ex: {"phone_spans": []}, desc="strip phone spans")
    ds = ds.cast_column("phone_spans", Sequence(Sequence(Value("float64"))))
    ds.save_to_disk(args.out)
    print(f"Wrote {len(ds)} CTC-only rows -> {args.out}")


if __name__ == "__main__":
    main()
