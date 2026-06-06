"""Build a flat MFA corpus dir from LibriSpeech / VCTK (Phase 2).

MFA wants a corpus directory where each utterance is an audio file beside a
`.lab` (or `.txt`) transcript of the *same stem*:

    corpus/
      1272-128104-0000.flac
      1272-128104-0000.lab      -> "MISTER QUILTER IS THE APOSTLE ..."
      ...

This script flattens the nested LibriSpeech / VCTK layouts into that shape with
symlinks (or copies) for the audio plus generated `.lab` files, so MFA can align
the whole corpus in one pass. The original audio is never modified.

LibriSpeech layout:  <root>/<spk>/<chapter>/<spk>-<chapter>-<utt>.flac
                     transcripts: <spk>-<chapter>.trans.txt  ("<id> WORDS...")
VCTK layout:         wav:  <root>/wav48_silence_trimmed/<spk>/<spk>_<utt>_mic1.flac
                     txt:  <root>/txt/<spk>/<spk>_<utt>.txt

Run (from repo root):
  python -m train.scripts.prepare_mfa_corpus --dataset librispeech \
      --src train/data/LibriSpeech/train-clean-100 \
      --out train/data/librispeech_corpus
  python -m train.scripts.prepare_mfa_corpus --dataset vctk \
      --src train/data/VCTK-Corpus-0.92 --out train/data/vctk_corpus

Then align with MFA (see scripts/README.md), pointing `--tg-dir` of
`prepare_aligned.py` at MFA's output.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def _link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists():
        return
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src, dst)
    except (OSError, NotImplementedError):
        # Windows without privilege / dev-mode -> fall back to copy.
        shutil.copy2(src, dst)


def _write_lab(dst: Path, transcript: str) -> None:
    dst.write_text(transcript.strip().upper() + "\n", encoding="utf-8")


def build_librispeech(src: Path, out: Path, copy: bool) -> int:
    n = 0
    for trans in src.rglob("*.trans.txt"):
        chapter_dir = trans.parent
        for line in trans.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            utt_id, _, text = line.partition(" ")
            audio = next(
                (chapter_dir / f"{utt_id}{ext}" for ext in (".flac", ".wav")
                 if (chapter_dir / f"{utt_id}{ext}").exists()),
                None,
            )
            if audio is None:
                continue
            _link_or_copy(audio, out / audio.name, copy)
            _write_lab(out / f"{utt_id}.lab", text)
            n += 1
    return n


def build_vctk(src: Path, out: Path, copy: bool) -> int:
    txt_root = src / "txt"
    wav_root = next(
        (src / d for d in ("wav48_silence_trimmed", "wav48") if (src / d).is_dir()),
        None,
    )
    if wav_root is None or not txt_root.is_dir():
        raise FileNotFoundError(f"VCTK txt/ or wav dir not found under {src}")

    n = 0
    for txt in txt_root.rglob("*.txt"):
        stem = txt.stem  # e.g. p225_001
        spk = txt.parent.name
        # mic1 is the preferred channel; fall back to any matching audio.
        candidates = [
            wav_root / spk / f"{stem}_mic1.flac",
            wav_root / spk / f"{stem}_mic1.wav",
            wav_root / spk / f"{stem}.flac",
            wav_root / spk / f"{stem}.wav",
        ]
        candidates += list((wav_root / spk).glob(f"{stem}*")) if (wav_root / spk).is_dir() else []
        audio = next((c for c in candidates if c.exists()), None)
        if audio is None:
            continue
        dst_audio = out / f"{stem}{audio.suffix}"
        _link_or_copy(audio, dst_audio, copy)
        _write_lab(out / f"{stem}.lab", txt.read_text(encoding="utf-8"))
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Flatten a corpus into an MFA-ready dir.")
    parser.add_argument("--dataset", choices=("librispeech", "vctk"), required=True)
    parser.add_argument("--src", required=True, help="dataset root")
    parser.add_argument("--out", required=True, help="MFA corpus dir to create")
    parser.add_argument(
        "--copy", action="store_true",
        help="copy audio instead of symlinking (use if symlinks are unavailable)",
    )
    args = parser.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builder = {"librispeech": build_librispeech, "vctk": build_vctk}[args.dataset]
    n = builder(src, out, args.copy)
    print(f"Prepared {n} utterances in {out} ({'copied' if args.copy else 'symlinked'}).")
    print("Next: run MFA align (see train/scripts/README.md).")


if __name__ == "__main__":
    main()
