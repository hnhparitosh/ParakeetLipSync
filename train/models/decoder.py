"""CTC decoding.

greedy_ctc_collapse: per-frame argmax -> collapse consecutive duplicates ->
drop <blank>, returning frame-aligned segments for timestamp extraction.
beam_decode: pyctcdecode beam search.
refine_segments: peak-midpoint boundary refinement. Phone-CTC argmax emits
1-2 frame spikes (measured on this repo's model AND on a SOTA WavLM-large
recogniser: 58-78 % of phones occupy a single 20 ms frame), so raw segment
extents are NOT usable as durations. refine_segments takes each segment's
centre as an anchor and puts boundaries at the midpoint between adjacent
anchors — the classic lip-sync fix (Rhubarb/Papagayo equivalent). Measured on
checkpoints/best.pt: mean phone duration 26 ms -> 167 ms, viseme churn
5.3 -> 4.1 changes/s.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

Segment = tuple[int, int, int]  # (token_id, start_frame, end_frame_exclusive)

# Private-use-area base: pyctcdecode is character/token oriented, so we hand it a
# throwaway 1-char-per-class alphabet and map the decoded chars back to ids.
_PUA_BASE = 0xE000


def greedy_ctc_collapse(pred_ids: Sequence[int], blank_id: int = 0) -> list[Segment]:
    """Collapse a sequence of per-frame argmax ids into non-blank segments.

    Standard CTC collapse: merge consecutive equal labels, drop blanks. Repeats
    of the same phoneme separated by a blank yield two segments (two occurrences).
    """
    segments: list[Segment] = []
    prev = blank_id
    start: int | None = None
    for i, raw in enumerate(pred_ids):
        token = int(raw)
        if token == prev:
            continue
        if prev != blank_id and start is not None:
            segments.append((prev, start, i))
        start = i if token != blank_id else None
        prev = token
    if prev != blank_id and start is not None:
        segments.append((prev, start, len(pred_ids)))
    return segments


def decode_ids(pred_ids: Sequence[int], blank_id: int = 0) -> list[int]:
    """Greedy-decoded phoneme id sequence (segments collapsed, blanks removed)."""
    return [tok for tok, _, _ in greedy_ctc_collapse(pred_ids, blank_id)]


def refine_segments(
    segments: Sequence[Segment],
    total_frames: int,
) -> list[Segment]:
    """Peak-midpoint boundary refinement of greedy CTC segments.

    Returns new (token, start_frame, end_frame) segments where the boundary
    between two adjacent emissions is the midpoint of their peak centres. The
    last segment extends to ``total_frames`` so the timeline covers the clip.

    Why: CTC phone models are "spiky" — a phone gets 1-2 frames of posterior
    mass, blank in between. Using argmax spans as durations yields 20 ms phones
    (72 % of decoded phones on best.pt) and visible mouth flicker. A CTC Viterbi
    pass over the decoded sequence recovers nothing (verified: it returns the
    identical 1-frame spans), so the timing must be reconstructed from peak
    anchors instead.
    """
    if not segments:
        return []
    centers = [(s + e - 1) / 2.0 for _, s, e in segments]
    out: list[Segment] = []
    for i, (tok, _sf, _ef) in enumerate(segments):
        start_f = 0 if i == 0 else (centers[i - 1] + centers[i]) / 2.0
        end_f = total_frames if i == len(segments) - 1 else (centers[i] + centers[i + 1]) / 2.0
        start_i = round(start_f)
        end_i = max(start_i + 1, round(end_f))
        if end_i > total_frames:
            end_i = max(start_i + 1, total_frames)
        out.append((tok, start_i, end_i))
    return out


@lru_cache(maxsize=8)
def _build_decoder(num_classes: int, blank_id: int, kenlm_model_path: str | None = None):
    """Cache a pyctcdecode decoder over a synthetic 1-char-per-class alphabet.

    The blank class maps to "" (pyctcdecode's blank convention); every other
    class maps to a unique Private-Use-Area code point. Pass
    ``kenlm_model_path`` to attach a phoneme n-gram LM (build one over CMUdict +
    your transcripts); without it this is a pure acoustic beam search.
    """
    from pyctcdecode import build_ctcdecoder

    labels = [
        "" if i == blank_id else chr(_PUA_BASE + i) for i in range(num_classes)
    ]
    return build_ctcdecoder(labels, kenlm_model_path=kenlm_model_path)


def beam_decode_ids(
    logits,
    num_classes: int,
    blank_id: int = 0,
    beam_width: int = 50,
    kenlm_model_path: str | None = None,
) -> list[int]:
    """Beam-search CTC decode (pyctcdecode) -> phoneme id sequence.

    `logits` is `[T, num_classes]` (numpy array or torch tensor). pyctcdecode
    consumes log-probabilities, so we log-softmax first. Returns ids only; beam
    search does not yield frame-level segments, so timestamp extraction keeps
    using `greedy_ctc_collapse`.

    ``kenlm_model_path`` optionally attaches a KenLM phone n-gram; it requires
    the optional ``kenlm`` bindings and a model built over an aligned corpus,
    neither of which ships here.
    """
    import numpy as np

    arr = logits.detach().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits)
    arr = arr.astype("float32")
    # log-softmax over the class axis
    arr = arr - arr.max(axis=-1, keepdims=True)
    log_probs = arr - np.log(np.exp(arr).sum(axis=-1, keepdims=True))

    decoder = _build_decoder(num_classes, blank_id, kenlm_model_path)
    text = decoder.decode(log_probs, beam_width=beam_width)
    # char-mode output: our PUA chars concatenated (drop any separator artifacts).
    return [ord(c) - _PUA_BASE for c in text if ord(c) >= _PUA_BASE]
