"""Evaluation metrics.

Covers PER (phoneme error rate via jiwer), realtime factor, boundary error vs
MFA pseudo-gold (ms), and CER:

  * per_breakdown   - S/D/I split of PER (deletions and insertions need
                      different fixes: data/regularisation vs LM/blank penalty).
  * boundary_prf    - boundary precision/recall/F1 at a tolerance, counting each
                      reference boundary at most once (sequential hit counting,
                      following SuperSeg's critique of the naive R-value).
  * posterior_stats - calibration diagnostics; very low entropy means the model
                      has memorised its training set.
"""

from __future__ import annotations

from collections.abc import Sequence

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


def per_breakdown(
    refs: Sequence[Sequence[int]],
    hyps: Sequence[Sequence[int]],
    vocab: dict,
) -> dict[str, float]:
    """PER split into substitution/deletion/insertion rates (fractions of |ref|).

    Computed with the same per-pair Levenshtein alignment as
    `boundary_abs_errors`, so it is consistent with the rest of the suite.
    Empty references are dropped, matching `phoneme_error_rate`.
    """
    total = subs = dels = ins = 0
    for ref, hyp in zip(refs, hyps):
        ref_sym = ids_to_symbols(ref, vocab)
        if not ref_sym:
            continue
        total += len(ref_sym)
        for op, _ri, _hi in align_sequences(ref_sym, ids_to_symbols(hyp, vocab)):
            if op == "sub":
                subs += 1
            elif op == "del":
                dels += 1
            elif op == "ins":
                ins += 1
    if total == 0:
        return {"per": 0.0, "sub": 0.0, "del": 0.0, "ins": 0.0}
    return {
        "per": (subs + dels + ins) / total,
        "sub": subs / total,
        "del": dels / total,
        "ins": ins / total,
    }


def realtime_factor(audio_seconds: float, inference_seconds: float) -> float:
    """audio_duration / inference_time. Target > 10x."""
    if inference_seconds <= 0:
        return float("inf")
    return audio_seconds / inference_seconds


# --- Boundary error vs MFA pseudo-gold -------------------------------------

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


# --- Boundary detection quality (SuperSeg-style sequential counting) -------

def boundary_prf(
    ref_boundaries: Sequence[float],
    hyp_boundaries: Sequence[float],
    tolerance: float = 0.02,
) -> dict[str, float]:
    """Boundary precision/recall/F1 at a tolerance, one hit per reference.

    Sequential matching (both lists must be sorted): a hypothesis boundary is
    consumed by the first reference boundary it can still match, and each
    reference boundary can be matched at most once. This avoids the classic
    R-value failure mode where a cluster of near-duplicates around one true
    boundary scores as multiple hits (over-segmentation looks great).

    Args:
        ref_boundaries / hyp_boundaries: boundary times (seconds), sorted.
        tolerance: max |hyp - ref| for a hit (0.02 = 20 ms, the standard
            phonetic-boundary tolerance; also report 10/30/50 ms curves).
    """
    ref = sorted(float(b) for b in ref_boundaries)
    hyp = sorted(float(b) for b in hyp_boundaries)
    hits = 0
    j = 0
    for b in ref:
        # advance j past hypotheses that are too early for this reference
        while j < len(hyp) and hyp[j] < b - tolerance:
            j += 1
        if j < len(hyp) and abs(hyp[j] - b) <= tolerance:
            hits += 1
            j += 1  # each reference (and hypothesis) is consumed at most once
    precision = hits / len(hyp) if hyp else 0.0
    recall = hits / len(ref) if ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "hits": float(hits)}


def posterior_stats(logits) -> dict[str, float]:
    """Calibration diagnostics from a logits tensor [..., V] (torch or numpy).

    Returns mean max posterior and mean predictive entropy in nats. Saturated
    posteriors (max ~0.98, entropy < 0.1) indicate memorisation/overfitting;
    they also make confidence-based UI unreliable. Healthy CTC phone models
    usually sit around 0.7-0.9 / 0.3-1.0.
    """
    import numpy as np

    arr = np.asarray(logits.detach().cpu().float() if hasattr(logits, "detach") else logits)
    if arr.size == 0:
        return {"mean_max_posterior": 0.0, "mean_entropy_nats": 0.0}
    last = arr.shape[-1]
    shifted = arr - arr.max(axis=-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True) + 1e-12)
    p = np.exp(logp)
    max_post = p.max(axis=-1)
    entropy = -(p * logp).sum(axis=-1)
    return {
        "mean_max_posterior": float(max_post.mean()),
        "mean_entropy_nats": float(entropy.mean()),
        "n_classes": float(last),
    }
