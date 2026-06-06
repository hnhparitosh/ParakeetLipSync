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


# --- Phase 2: boundary error vs MFA pseudo-gold ----------------------------

def align_sequences(ref: Sequence, hyp: Sequence) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment of two token sequences.

    Returns operations `(op, ref_idx, hyp_idx)` where `op` is one of
    `equal`/`sub`/`del`/`ins`. Used to pair predicted phonemes with reference
    phonemes before measuring boundary timing error (only paired phonemes have a
    comparable boundary).
    """
    n, m = len(ref), len(hyp)
    # cost[i][j] = edit distance ref[:i] vs hyp[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1])
            cost[i][j] = min(sub, cost[i - 1][j] + 1, cost[i][j - 1] + 1)

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("equal" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def boundary_abs_errors(
    ref_symbols: Sequence[str],
    ref_spans: Sequence[Sequence[float]],
    hyp_symbols: Sequence[str],
    hyp_spans: Sequence[Sequence[float]],
) -> list[float]:
    """Per-phoneme |predicted_start - reference_start| (seconds) for paired phones.

    Boundaries are only comparable where the decoded sequence aligns to the
    reference (equal/substitution pairs); inserted/deleted phones contribute no
    boundary sample. Returns one absolute start-time error per paired phoneme so
    the caller can aggregate a mean across utterances.
    """
    errors: list[float] = []
    for op, ri, hi in align_sequences(ref_symbols, hyp_symbols):
        if op in ("equal", "sub") and ri is not None and hi is not None:
            errors.append(abs(hyp_spans[hi][0] - ref_spans[ri][0]))
    return errors
