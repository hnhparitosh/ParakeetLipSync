"""phoneme + viseme timeline JSON exporter.

End-to-end: audio -> WhisperCTC logits -> greedy CTC decode -> phoneme timeline
-> Preston-Blair viseme timeline (adjacent equal visemes merged). Output schema:
{"phonemes": [...], "visemes": [...]}.

Run (from repo root):
  python -m train.inference.export_json path/to/audio.wav \
      --config train/configs/inference.yaml --out out.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from train.inference.infer import CTCInference
from train.inference.timestamps import frames_to_timeline
from train.models.decoder import greedy_ctc_collapse
from train.preprocessing.vocab import load_vocab


def phonemes_to_visemes(timeline: list[dict], viseme_map: dict) -> list[dict]:
    """Map phonemes to Preston-Blair visemes, merging adjacent equal visemes."""
    visemes: list[dict] = []
    for phone in timeline:
        viseme = viseme_map.get(phone["symbol"], "rest")
        if visemes and visemes[-1]["viseme"] == viseme:
            visemes[-1]["end"] = phone["end"]
        else:
            visemes.append(
                {"viseme": viseme, "start": phone["start"], "end": phone["end"]}
            )
    return visemes


def export(audio_path: str, cfg) -> dict:
    vocab = load_vocab(cfg.output.vocab_path)
    with open(cfg.output.viseme_map_path, encoding="utf-8") as f:
        viseme_map = json.load(f)

    engine = CTCInference(cfg.model.checkpoint)
    logits, _duration = engine.logits(audio_path)
    pred_ids = logits.argmax(-1).tolist()
    segments = greedy_ctc_collapse(pred_ids, blank_id=vocab["blank_id"])
    # Refined timestamps use the checkpoint's frame rate (20 ms or 10 ms); raw
    # argmax spans are 1-2 frame spikes, not durations.
    phonemes = frames_to_timeline(
        segments,
        vocab,
        engine.frame_duration,
        total_frames=logits.shape[0],
    )
    visemes = (
        phonemes_to_visemes(phonemes, viseme_map)
        if cfg.output.merge_adjacent_visemes
        else [
            {"viseme": viseme_map.get(p["symbol"], "rest"), "start": p["start"], "end": p["end"]}
            for p in phonemes
        ]
    )
    return {"phonemes": phonemes, "visemes": visemes}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio -> phoneme/viseme timeline JSON.")
    parser.add_argument("audio")
    parser.add_argument("--config", default="train/configs/inference.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = export(args.audio, OmegaConf.load(args.config))
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out} ({len(result['phonemes'])} phonemes, "
              f"{len(result['visemes'])} visemes)")
    else:
        print(text)


if __name__ == "__main__":
    main()
