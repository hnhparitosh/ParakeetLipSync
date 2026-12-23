"""Split a saved MFA-aligned dataset into train/dev for boundary-aware training.

Boundary F1@20ms can be logged during training when `data.aligned_dev_dirs`
points at a held-out aligned dataset. This helper makes that split from the
output of `prepare_aligned.py`:

  python -m train.scripts.split_aligned \
      --in train/data/librispeech_aligned_ds \
      --train-out train/data/librispeech_aligned_train_ds \
      --dev-out train/data/librispeech_aligned_dev_ds \
      --dev-utts 500

The split is by utterance (seeded). ``prepare_aligned.py`` stores a ``speaker``
column (the audio's parent directory) when present; ``--by-speaker`` uses that
column when available and otherwise parses LibriSpeech ids
(``1272-128104-0000``) by the first hyphen. Whole speakers are held out until
`--dev-utts` is reached.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from datasets import load_from_disk


def _speaker_of(utt_id: str) -> str:
    return str(utt_id).split("-")[0]


def split_indices(
    utt_ids: list[str],
    dev_utts: int,
    seed: int,
    by_speaker: bool,
    speakers: list[str] | None = None,
) -> tuple[list[int], list[int]]:
    if dev_utts <= 0 or dev_utts >= len(utt_ids):
        raise ValueError(f"dev_utts must be in (0, {len(utt_ids)}), got {dev_utts}")
    if not by_speaker:
        indices = list(range(len(utt_ids)))
        random.Random(seed).shuffle(indices)
        return sorted(indices[dev_utts:]), sorted(indices[:dev_utts])

    groups: dict[str, list[int]] = {}
    for i, utt in enumerate(utt_ids):
        speaker = speakers[i] if speakers is not None else _speaker_of(utt)
        groups.setdefault(str(speaker), []).append(i)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    dev_idx: list[int] = []
    for name in names:
        if len(dev_idx) >= dev_utts:
            break
        dev_idx.extend(groups[name])
    dev_set = set(dev_idx)
    return (
        [i for i in range(len(utt_ids)) if i not in dev_set],
        sorted(dev_idx),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Split an aligned dataset into train/dev.")
    parser.add_argument("--in", dest="inp", required=True, help="source saved dataset")
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--dev-out", required=True)
    parser.add_argument("--dev-utts", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--by-speaker",
        action="store_true",
        help="hold out whole speakers (LibriSpeech utt ids: spk-chapter-utt)",
    )
    args = parser.parse_args()

    ds = load_from_disk(args.inp)
    utt_ids = ds["utt_id"] if "utt_id" in ds.column_names else [str(i) for i in range(len(ds))]
    speakers = ds["speaker"] if "speaker" in ds.column_names else None
    train_idx, dev_idx = split_indices(
        utt_ids, args.dev_utts, args.seed, args.by_speaker, speakers
    )
    train_ds = ds.select(train_idx)
    dev_ds = ds.select(dev_idx)

    Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
    train_ds.save_to_disk(args.train_out)
    dev_ds.save_to_disk(args.dev_out)
    print(
        f"Wrote {len(train_ds)} train -> {args.train_out} and "
        f"{len(dev_ds)} dev -> {args.dev_out} "
        f"({'speaker-disjoint' if args.by_speaker else 'utterance-random'})."
    )


if __name__ == "__main__":
    main()
