"""Reorganize exported Common Voice client folders into MFA-friendly buckets.

Common Voice has ~2 clips per client_id, so thousands of tiny speakers would make
MFA's per-speaker jobs inefficient. This script:

  * holds out a deterministic 2% of client_ids (client-disjoint) as dev;
  * groups the remaining clients into 100 synthetic speaker buckets for MFA;
  * groups dev clients into 10 buckets (no train leakage);
  * hardlinks WAV/lab files (falls back to copy).

Run after (or while) export_common_voice.py; it is idempotent.

    uv run --project train python -m train.scripts.bucket_common_voice
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

SRC = Path("train/data/cv_corpus")
TRAIN = Path("train/data/cv_train_corpus")
DEV = Path("train/data/cv_dev_corpus")
DEV_PER_MILLE = 20  # 2% of client_ids


def _hash(value: str) -> int:
    return int(hashlib.md5(value.encode("utf-8")).hexdigest()[:8], 16)


def _place(src: Path, dst: Path) -> bool:
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return True


def main() -> None:
    clients = sorted(p for p in SRC.iterdir() if p.is_dir())
    train_n = dev_n = 0
    train_clients = dev_clients = 0
    for client in clients:
        h = _hash(client.name)
        is_dev = h % 1000 < DEV_PER_MILLE
        bucket = f"bucket_{h % 100:02d}" if not is_dev else f"dev_{h % 10:02d}"
        dest_root = DEV if is_dev else TRAIN
        if is_dev:
            dev_clients += 1
        else:
            train_clients += 1
        for src in client.iterdir():
            if src.suffix.lower() not in (".wav", ".lab"):
                continue
            if _place(src, dest_root / bucket / src.name):
                if is_dev:
                    dev_n += 1
                else:
                    train_n += 1
    print(
        f"train clients={train_clients} files={train_n} -> {TRAIN}\n"
        f"dev clients={dev_clients} files={dev_n} -> {DEV}"
    )


if __name__ == "__main__":
    main()
