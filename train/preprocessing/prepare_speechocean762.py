"""speechocean762 -> normalized CTC training data.

Loads `mispeech/speechocean762`, flattens per-word `phones` to utterance-level
ARPABET sequences (stress stripped via `vocab.strip_stress`), encodes to CTC
ids, and casts audio to 16 kHz mono for `WhisperFeatureExtractor`.

The `phones` field is the *intended* pronunciation; `phones-accuracy` scores how
well each was realized (0/1/2). `min_phone_accuracy` optionally drops low-scoring
phones to reduce L2 label noise (default 0 = keep all).

speechocean762 has NO phoneme timestamps, so it supports CTC training + PER
evaluation only. Boundary supervision comes from MFA-aligned corpora.

Run (from repo root):
  python -m train.preprocessing.prepare_speechocean762            # print stats
  python -m train.preprocessing.prepare_speechocean762 --save     # save_to_disk
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Audio, Sequence, Value, load_dataset

from train.preprocessing.vocab import encode, load_vocab, strip_stress

DATASET_ID = "mispeech/speechocean762"
TARGET_SR = 16000

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PROCESSED_DIR = _REPO_ROOT / "train" / "data" / "speechocean762_processed"

_KEEP_COLUMNS = ("audio", "phones", "phone_ids", "phone_spans", "text", "speaker")


def extract_phones(words: list[dict], min_phone_accuracy: float = 0.0) -> list[str]:
    """Flatten per-word `phones` into an utterance-level phone list (with stress).

    Applies the per-phone accuracy filter when lengths align; otherwise keeps the
    whole word (defensive against occasional length mismatches).
    """
    phones: list[str] = []
    for word in words:
        wphones = word.get("phones") or []
        waccs = word.get("phones-accuracy")
        if waccs is not None and len(waccs) == len(wphones):
            phones.extend(
                ph for ph, acc in zip(wphones, waccs)
                if acc is None or acc >= min_phone_accuracy
            )
        else:
            phones.extend(wphones)
    return phones


def build_dataset(split: str, min_phone_accuracy: float = 0.0, vocab: dict | None = None):
    """Return an HF Dataset with columns: audio(undecoded), phones, phone_ids, text, speaker.

    Audio is kept undecoded (`Audio(decode=False)` -> {"bytes", "path"}) so we
    can decode with soundfile/librosa in the collator. This avoids the
    `torchcodec` dependency that `datasets` 4.x requires for on-access decoding
    (fragile on Windows). Resampling to 16 kHz happens at decode time.
    """
    vocab = vocab if vocab is not None else load_vocab()
    ds = load_dataset(DATASET_ID, split=split)
    ds = ds.cast_column("audio", Audio(decode=False))

    def _map(example: dict) -> dict:
        raw = extract_phones(example["words"], min_phone_accuracy)
        example["phones"] = [strip_stress(p) for p in raw]
        example["phone_ids"] = encode(raw, vocab)
        # speechocean762 has no timestamps; frame-CE uses phone_spans from
        # MFA-aligned corpora only.
        example["phone_spans"] = []
        return example

    drop = [c for c in ds.column_names if c not in _KEEP_COLUMNS]
    ds = ds.map(_map, remove_columns=drop, desc=f"prepare[{split}]")
    # Empty Python lists infer List(null); give the column the same type as the
    # aligned datasets so they can be concatenated for training.
    return ds.cast_column("phone_spans", Sequence(Sequence(Value("float64"))))


def _print_stats(split: str, ds, vocab: dict) -> None:
    n = len(ds)
    lengths = [len(p) for p in ds["phone_ids"]]
    unk = vocab["unk_id"]
    unk_count = sum(ids.count(unk) for ids in ds["phone_ids"])
    total = sum(lengths)
    print(
        f"[{split}] {n} utts | phones: total={total} "
        f"avg={total / max(n, 1):.1f} max={max(lengths) if lengths else 0} | "
        f"<unk>={unk_count} ({100 * unk_count / max(total, 1):.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare speechocean762 for CTC training.")
    parser.add_argument("--min-phone-accuracy", type=float, default=0.0)
    parser.add_argument("--save", action="store_true", help="save_to_disk under train/data/")
    args = parser.parse_args()

    vocab = load_vocab()
    for split in ("train", "test"):
        ds = build_dataset(split, args.min_phone_accuracy, vocab)
        _print_stats(split, ds, vocab)
        if args.save:
            out = _PROCESSED_DIR / split
            out.parent.mkdir(parents=True, exist_ok=True)
            ds.save_to_disk(str(out))
            print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
