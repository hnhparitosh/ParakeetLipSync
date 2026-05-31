"""CTC decoding.

greedy_ctc_collapse: per-frame argmax -> collapse consecutive duplicates ->
drop <blank>, returning frame-aligned segments for timestamp extraction.
beam_decode: pyctcdecode beam search (Phase 2).
"""

from __future__ import annotations

from typing import Sequence

Segment = tuple[int, int, int]  # (token_id, start_frame, end_frame_exclusive)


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


def beam_decode(*args, **kwargs):  # noqa: D401 - Phase 2
    raise NotImplementedError("Beam search (pyctcdecode) lands in Phase 2.")
