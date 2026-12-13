"""Export Common Voice parquet shards to an MFA-ready corpus.

Writes train/data/cv_corpus/<client_id>/cv_<index>.wav + .lab. Filters noisy
rows (up_votes >= 2, down_votes == 0, 1-15 s) and resamples to 16 kHz mono so
the MFA and training stacks see the same format as LibriSpeech.

Run from the repo root (can be re-run as more shards finish):
    uv run --project train python -m train.scripts.export_common_voice
"""
from __future__ import annotations

import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import pyarrow.parquet as pq
import soundfile as sf

SRC = Path("train/data/common_voice_hf/en")
OUT = Path("train/data/cv_corpus")
MIN_SECONDS = 1.0
MAX_SECONDS = 15.0

ANON = "anonymous"


def _safe(value) -> str:
    text = str(value or ANON)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:80] or ANON


def write_one(args: tuple[str, dict]) -> bool:
    key, row = args
    audio = row.get("audio") or {}
    data = audio.get("bytes") if isinstance(audio, dict) else None
    if data is None:
        src = audio.get("path") if isinstance(audio, dict) else None
        if not src or not Path(src).exists():
            return False
        data = Path(src).read_bytes()
    sentence = str(row.get("sentence") or "").strip().replace("\n", " ")
    if not sentence:
        return False
    try:
        up = int(row.get("up_votes") or 0)
        down = int(row.get("down_votes") or 0)
    except (TypeError, ValueError):
        up, down = 2, 0
    if up < 2 or down > 0:
        return False
    try:
        wav, _sr = librosa.load(io.BytesIO(data), sr=16000, mono=True)
    except Exception:  # noqa: BLE001 - skip undecodable clips
        return False
    seconds = len(wav) / 16000
    if seconds < MIN_SECONDS or seconds > MAX_SECONDS:
        return False
    speaker = _safe(row.get("client_id"))
    out_dir = OUT / speaker
    stem = f"cv_{key}"
    wav_path = out_dir / f"{stem}.wav"
    lab_path = out_dir / f"{stem}.lab"
    if wav_path.exists() and lab_path.exists():
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, wav, 16000)
    lab_path.write_text(sentence.upper() + "\n", encoding="utf-8")
    return True


def main() -> None:
    files = sorted(SRC.glob("*.parquet"))
    if not files:
        sys.exit(f"No parquet files under {SRC}")
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, path in enumerate(files, 1):
            pf = pq.ParquetFile(path)
            if i == 1:
                print("schema:", pf.schema_arrow, flush=True)
            n = 0
            row_base = 0
            for batch_no, batch in enumerate(pf.iter_batches(batch_size=512)):
                rows = batch.to_pylist()
                shard = path.name.split("-")[1]
                jobs = [(f"{shard}_{row_base + j:07d}", r) for j, r in enumerate(rows)]
                for ok in pool.map(write_one, jobs):
                    n += int(ok)
                row_base += len(rows)
                if batch_no % 10 == 0:
                    print(f"  [{i}/{len(files)}] {path.name} batch {batch_no} wrote {n}", flush=True)
            total += n
            print(f"[{i}/{len(files)}] {path.name}: wrote {n} (total {total})", flush=True)
    print(f"DONE: {total} utterances -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
