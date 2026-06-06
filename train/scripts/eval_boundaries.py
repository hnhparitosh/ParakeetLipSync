"""Phase 2 eval: PER + boundary error on an MFA-aligned set.

Loads a trained checkpoint and a saved aligned dataset (from
`prepare_aligned.py`) and reports, on native English with real boundaries:

  * PER (greedy or beam decode)
  * mean boundary error (ms) = |predicted phoneme start - MFA start|, over
    phonemes that align between hypothesis and reference. This is **MFA
    agreement**, not human-gold (PLAN.md §0).
  * realtime factor (audio seconds / inference seconds)

Boundary error always uses greedy segments (beam search yields no frame-level
timing); `--decode beam` only changes how PER is computed.

Run (from repo root):
  python -m train.scripts.eval_boundaries \
      --checkpoint train/checkpoints/best.pt \
      --aligned-dir train/data/librispeech_aligned_ds \
      --max 500 --decode greedy
"""

from __future__ import annotations

import argparse
import time

from datasets import load_from_disk

from train.inference.infer import CTCInference
from train.models.decoder import beam_decode_ids, decode_ids, greedy_ctc_collapse
from train.preprocessing.vocab import load_vocab
from train.training.metrics import boundary_abs_errors, phoneme_error_rate, realtime_factor

FRAME_DURATION = 0.02  # 50 fps whisper-base encoder


def _audio_path(example: dict) -> str:
    # Prefer the plain audio_path column (full absolute path).
    # Fallback: the HF Audio field — but Audio(decode=False) strips the directory
    # to just the filename, so datasets built without audio_path need a rebuild.
    path = example.get("audio_path")
    if path:
        return path
    audio = example.get("audio", {})
    path = audio.get("path") if isinstance(audio, dict) else audio
    if not path:
        raise ValueError(
            "Aligned dataset has no usable audio path. "
            "Rebuild with prepare_aligned.py (it now saves an audio_path column)."
        )
    return path


def evaluate(checkpoint: str, aligned_dir: str, max_utts: int, decode: str, beam_width: int):
    vocab = load_vocab()
    symbols = vocab["symbols"]
    blank_id = vocab["blank_id"]
    engine = CTCInference(checkpoint)

    ds = load_from_disk(aligned_dir)
    if max_utts and max_utts < len(ds):
        ds = ds.select(range(max_utts))

    refs, hyps = [], []
    all_boundary_errors: list[float] = []
    total_audio = 0.0
    total_infer = 0.0

    for ex in ds:
        t0 = time.perf_counter()
        logits, duration = engine.logits(_audio_path(ex))
        total_infer += time.perf_counter() - t0
        total_audio += duration

        pred_ids = logits.argmax(-1).tolist()
        segments = greedy_ctc_collapse(pred_ids, blank_id)

        # PER hypothesis: greedy ids, or beam over the (unpadded) logits.
        if decode == "beam":
            hyp_ids = beam_decode_ids(logits, vocab["num_classes"], blank_id, beam_width)
        else:
            hyp_ids = [tok for tok, _, _ in segments]

        refs.append(ex["phone_ids"])
        hyps.append(hyp_ids)

        # Boundary error: greedy segment starts vs MFA spans.
        hyp_symbols = [symbols[tok] for tok, _, _ in segments]
        hyp_spans = [[s * FRAME_DURATION, e * FRAME_DURATION] for _, s, e in segments]
        all_boundary_errors.extend(
            boundary_abs_errors(ex["phones"], ex["phone_spans"], hyp_symbols, hyp_spans)
        )

    per = phoneme_error_rate(refs, hyps, vocab)
    rtf = realtime_factor(total_audio, total_infer)
    mean_ms = 1000.0 * sum(all_boundary_errors) / len(all_boundary_errors) if all_boundary_errors else float("nan")

    print(f"utterances        : {len(ds)}")
    print(f"decode            : {decode}" + (f" (beam={beam_width})" if decode == "beam" else ""))
    print(f"PER               : {per:.4f}")
    print(f"boundary error    : {mean_ms:.1f} ms (MFA-agreement, n={len(all_boundary_errors)} phones)")
    print(f"realtime factor   : {rtf:.1f}x  ({total_audio:.1f}s audio / {total_infer:.2f}s infer)")
    return per, mean_ms, rtf


def main() -> None:
    parser = argparse.ArgumentParser(description="PER + boundary error on an aligned set.")
    parser.add_argument("--checkpoint", default="train/checkpoints/best.pt")
    parser.add_argument("--aligned-dir", required=True)
    parser.add_argument("--max", type=int, default=500, help="cap utterances (0 = all)")
    parser.add_argument("--decode", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=50)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.aligned_dir, args.max, args.decode, args.beam_width)


if __name__ == "__main__":
    main()
