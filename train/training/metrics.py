"""Evaluation metrics.

Phase 1: PER (phoneme error rate via jiwer) and realtime factor.
Phase 2: boundary error vs MFA pseudo-gold (ms), CER.
"""

from __future__ import annotations

from typing import Sequence

import jiwer


def ids_to_symbols(ids: Sequence[int], vocab: dict) -> list[str]:
    symbols = vocab["symbols"]
    return [symbols[i] for i in ids if 0 <= i < len(symbols)]


def phoneme_error_rate(
    refs: Sequence[Sequence[int]],
    hyps: Sequence[Sequence[int]],
    vocab: dict,
) -> float:
    """PER over phoneme-id sequences = edit distance / total reference phonemes.

    Each phoneme is treated as a token; jiwer.wer over space-joined symbols gives
    the standard substitution+insertion+deletion error rate.
    """
    ref_strs = [" ".join(ids_to_symbols(r, vocab)) for r in refs]
    hyp_strs = [" ".join(ids_to_symbols(h, vocab)) for h in hyps]
    # jiwer needs non-empty references; drop pairs whose reference is empty.
    pairs = [(r, h) for r, h in zip(ref_strs, hyp_strs) if r.strip()]
    if not pairs:
        return 0.0
    ref_strs, hyp_strs = map(list, zip(*pairs))
    return float(jiwer.wer(ref_strs, hyp_strs))


def realtime_factor(audio_seconds: float, inference_seconds: float) -> float:
    """audio_duration / inference_time. Target > 10x."""
    if inference_seconds <= 0:
        return float("inf")
    return audio_seconds / inference_seconds
