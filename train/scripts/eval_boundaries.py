"""PER + boundary metrics on an MFA-aligned set.

Loads a trained checkpoint and a saved aligned dataset (from
`prepare_aligned.py`) and reports, on native English with real boundaries:

  * PER (greedy or beam decode), split into substitution/deletion/insertion
  * mean boundary error (ms) for BOTH boundary rules:
      - argmax  : raw CTC segment starts
      - midpoint: peak-midpoint refined starts (what the app now uses; see
                  models/decoder.refine_segments)
  * boundary precision/recall/F1 @ 20 ms (each reference counted once,
    SuperSeg-style sequential matching — metrics.boundary_prf)
  * realtime factor (audio seconds / inference seconds)

All boundary numbers are **MFA agreement**, not human gold (PLAN.md §0).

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
from train.models.decoder import (
    beam_decode_ids,
    greedy_ctc_collapse,
    refine_segments,
)
from train.preprocessing.vocab import load_vocab
from train.training.metrics import (
    boundary_abs_errors,
    boundary_prf,
    per_breakdown,
    phoneme_error_rate,
    realtime_factor,
)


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


def evaluate(
    checkpoint: str,
    aligned_dir: str,
    max_utts: int,
    decode: str,
    beam_width: int,
    kenlm_model_path: str | None = None,
):
    vocab = load_vocab()
    symbols = vocab["symbols"]
    blank_id = vocab["blank_id"]
    engine = CTCInference(checkpoint)
    frame_duration = engine.frame_duration

    ds = load_from_disk(aligned_dir)
    if max_utts and max_utts < len(ds):
        ds = ds.select(range(max_utts))

    refs, hyps = [], []
    argmax_errors: list[float] = []
    midpoint_errors: list[float] = []
    ref_boundaries: list[float] = []
    hyp_argmax_boundaries: list[float] = []
    hyp_midpoint_boundaries: list[float] = []
    total_audio = 0.0
    total_infer = 0.0

    for ex in ds:
        t0 = time.perf_counter()
        logits, duration = engine.logits(_audio_path(ex))
        total_infer += time.perf_counter() - t0
        total_audio += duration

        n_frames = max(1, logits.shape[0])
        pred_ids = logits.argmax(-1).tolist()
        segments = greedy_ctc_collapse(pred_ids, blank_id)
        refined = refine_segments(segments, n_frames)

        # PER hypothesis: greedy ids, or beam over the (unpadded) logits.
        if decode == "beam":
            hyp_ids = beam_decode_ids(
                logits,
                vocab["num_classes"],
                blank_id,
                beam_width,
                kenlm_model_path=kenlm_model_path,
            )
        else:
            hyp_ids = [tok for tok, _, _ in segments]

        refs.append(ex["phone_ids"])
        hyps.append(hyp_ids)

        # Boundary error under both rules vs MFA spans.
        hyp_symbols = [symbols[tok] for tok, _, _ in segments]
        argmax_spans = [[s * frame_duration, e * frame_duration] for _, s, e in segments]
        mid_spans = [[s * frame_duration, e * frame_duration] for _, s, e in refined]
        argmax_errors.extend(
            boundary_abs_errors(ex["phones"], ex["phone_spans"], hyp_symbols, argmax_spans)
        )
        midpoint_errors.extend(
            boundary_abs_errors(ex["phones"], ex["phone_spans"], hyp_symbols, mid_spans)
        )
        # Detection-style metrics over all reference starts (per utterance).
        ref_boundaries.extend(span[0] for span in ex["phone_spans"])
        hyp_argmax_boundaries.extend(s * frame_duration for _, s, _ in segments)
        hyp_midpoint_boundaries.extend(s * frame_duration for _, s, _ in refined)

    per = phoneme_error_rate(refs, hyps, vocab)
    breakdown = per_breakdown(refs, hyps, vocab)
    rtf = realtime_factor(total_audio, total_infer)

    def _mean(xs: list[float]) -> float:
        return 1000.0 * sum(xs) / len(xs) if xs else float("nan")

    prf_argmax = boundary_prf(ref_boundaries, hyp_argmax_boundaries, 0.02)
    prf_mid = boundary_prf(ref_boundaries, hyp_midpoint_boundaries, 0.02)

    print(f"utterances        : {len(ds)}")
    print(f"decode            : {decode}" + (f" (beam={beam_width})" if decode == "beam" else ""))
    print(
        f"PER               : {per:.4f} "
        f"(sub {breakdown['sub']:.3f} / del {breakdown['del']:.3f} / ins {breakdown['ins']:.3f})"
    )
    print(
        f"boundary error    : argmax {_mean(argmax_errors):6.1f} ms | "
        f"midpoint {_mean(midpoint_errors):6.1f} ms  (MFA-agreement, "
        f"n={len(argmax_errors)} paired phones)"
    )
    print(
        f"boundary F1@20ms  : argmax {prf_argmax['f1']:.3f} (P {prf_argmax['precision']:.3f} "
        f"R {prf_argmax['recall']:.3f}) | midpoint {prf_mid['f1']:.3f} "
        f"(P {prf_mid['precision']:.3f} R {prf_mid['recall']:.3f})"
    )
    print(f"realtime factor   : {rtf:.1f}x  ({total_audio:.1f}s audio / {total_infer:.2f}s infer)")
    return per, _mean(midpoint_errors), rtf


def main() -> None:
    parser = argparse.ArgumentParser(description="PER + boundary metrics on an aligned set.")
    parser.add_argument("--checkpoint", default="train/checkpoints/best.pt")
    parser.add_argument("--aligned-dir", required=True)
    parser.add_argument("--max", type=int, default=500, help="cap utterances (0 = all)")
    parser.add_argument("--decode", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument(
        "--kenlm",
        default=None,
        help="optional KenLM phone n-gram (only used with --decode beam)",
    )
    args = parser.parse_args()
    evaluate(
        args.checkpoint,
        args.aligned_dir,
        args.max,
        args.decode,
        args.beam_width,
        args.kenlm,
    )


if __name__ == "__main__":
    main()
