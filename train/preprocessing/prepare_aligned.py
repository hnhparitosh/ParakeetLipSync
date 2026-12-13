"""MFA-aligned corpus -> CTC dataset with phoneme boundaries.

Consumes a flat corpus of audio + MFA TextGrids (see
`scripts/prepare_mfa_corpus.py` + the MFA run documented in `scripts/README.md`)
and emits an HF `Dataset` carrying, per utterance:

  audio       undecoded {"bytes": None, "path": ...} (decoded in the collator)
  phones      stress-stripped CMU-39 ARPABET phone list (silence dropped)
  phone_ids   CTC class ids (vocab.encode)
  phone_spans [[start_s, end_s], ...] aligned 1:1 with `phones` (from the TextGrid)
  utt_id      file stem

Unlike speechocean762, this data has real per-phoneme boundaries, so it powers
the boundary-error metric (see `scripts/eval_boundaries.py`) in addition to
PER/CTC training. Works for any `english_us_arpa`-aligned corpus (LibriSpeech,
VCTK, ...).

Run (from repo root), after MFA has produced TextGrids:
  python -m train.preprocessing.prepare_aligned \
      --wav-dir   train/data/librispeech_corpus \
      --tg-dir    train/data/librispeech_aligned \
      --out       train/data/librispeech_aligned_ds
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Audio, Dataset

from train.preprocessing.textgrid import phone_tier
from train.preprocessing.vocab import encode, load_vocab, strip_stress

TARGET_SR = 16000

# MFA english_us_arpa non-phone labels: silence, short pause, spoken-noise, OOV.
# These carry no viseme and must not enter the phoneme sequence.
MFA_NON_PHONES = {"", "sil", "sp", "spn", "<eps>", "noise", "sil)"}

_AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")


def normalize_mfa_phone(label: str) -> str | None:
    """MFA phone label -> CMU-39 ARPABET, or None to drop (silence/noise)."""
    if label.strip().lower() in MFA_NON_PHONES:
        return None
    return strip_stress(label)


def _intervals_to_phones(intervals) -> tuple[list[str], list[list[float]]]:
    """Split a phones tier into (phones, spans), dropping silence intervals."""
    phones: list[str] = []
    spans: list[list[float]] = []
    for xmin, xmax, text in intervals:
        phone = normalize_mfa_phone(text)
        if phone is None:
            continue
        phones.append(phone)
        spans.append([round(float(xmin), 4), round(float(xmax), 4)])
    return phones, spans


def _match_pairs(wav_dir: Path, tg_dir: Path) -> list[tuple[Path, Path]]:
    """Match audio files to TextGrids by stem (recursively)."""
    textgrids = {p.stem: p for p in tg_dir.rglob("*.TextGrid")}
    pairs: list[tuple[Path, Path]] = []
    for audio in wav_dir.rglob("*"):
        if audio.suffix.lower() in _AUDIO_EXTS and audio.stem in textgrids:
            pairs.append((audio, textgrids[audio.stem]))
    pairs.sort(key=lambda p: p[0].stem)
    return pairs


def build_aligned_dataset(
    wav_dir: str | Path,
    tg_dir: str | Path,
    vocab: dict | None = None,
    min_phones: int = 1,
) -> Dataset:
    """Build an HF Dataset (with boundaries) from a wav dir + MFA TextGrid dir."""
    vocab = vocab if vocab is not None else load_vocab()
    pairs = _match_pairs(Path(wav_dir), Path(tg_dir))
    if not pairs:
        raise FileNotFoundError(
            f"No (audio, TextGrid) stem matches between {wav_dir} and {tg_dir}. "
            "Did MFA finish aligning the corpus?"
        )

    rows = []
    skipped = 0
    for audio_path, tg_path in pairs:
        phones, spans = _intervals_to_phones(phone_tier(tg_path))
        if len(phones) < min_phones:
            skipped += 1
            continue
        rows.append(
            {
                "audio": str(audio_path.resolve()),
                "audio_path": str(audio_path.resolve()),  # absolute: collator uses this
                "phones": phones,
                "phone_ids": encode(phones, vocab),
                "phone_spans": spans,
                "utt_id": audio_path.stem,
                # Corpus dirs are speaker dirs (LibriSpeech/VCTK/Common Voice),
                # used by split_aligned.py for speaker-disjoint dev splits.
                "speaker": audio_path.parent.name,
            }
        )

    ds = Dataset.from_list(rows)
    # decode=False -> {"bytes": None, "path": ...}; the collator decodes via
    # soundfile/librosa, matching the speechocean762 path (avoids torchcodec).
    ds = ds.cast_column("audio", Audio(decode=False))
    print(f"Built {len(ds)} aligned utterances ({skipped} skipped: too few phones).")
    return ds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MFA TextGrids + audio -> aligned CTC dataset (with boundaries)."
    )
    parser.add_argument("--wav-dir", required=True, help="dir of audio files (recursive)")
    parser.add_argument("--tg-dir", required=True, help="dir of MFA .TextGrid files (recursive)")
    parser.add_argument("--out", required=True, help="save_to_disk target")
    parser.add_argument("--min-phones", type=int, default=1)
    args = parser.parse_args()

    ds = build_aligned_dataset(args.wav_dir, args.tg_dir, min_phones=args.min_phones)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
