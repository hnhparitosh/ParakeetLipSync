"""CTC decoding.

greedy_ctc_collapse: per-frame argmax -> collapse consecutive duplicates ->
drop <blank>, returning frame-aligned segments for timestamp extraction.
beam_decode: pyctcdecode beam search (Phase 2).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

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


@lru_cache(maxsize=4)
def _build_decoder(num_classes: int, blank_id: int):
    """Cache a pyctcdecode decoder over a synthetic 1-char-per-class alphabet.

    The blank class maps to "" (pyctcdecode's blank convention); every other
    class maps to a unique Private-Use-Area code point. No LM is attached, so
    this is a pure acoustic beam search over the CTC posteriors.
    """
    from pyctcdecode import build_ctcdecoder

    labels = [
        "" if i == blank_id else chr(_PUA_BASE + i) for i in range(num_classes)
    ]
    return build_ctcdecoder(labels)


def beam_decode_ids(
    logits,
    num_classes: int,
    blank_id: int = 0,
    beam_width: int = 50,
) -> list[int]:
    """Beam-search CTC decode (pyctcdecode) -> phoneme id sequence.

    `logits` is `[T, num_classes]` (numpy array or torch tensor). pyctcdecode
    consumes log-probabilities, so we log-softmax first. Returns ids only; beam
    search does not yield frame-level segments, so timestamp extraction keeps
    using `greedy_ctc_collapse`.
    """
    import numpy as np

    arr = logits.detach().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits)
    arr = arr.astype("float32")
    # log-softmax over the class axis
    arr = arr - arr.max(axis=-1, keepdims=True)
    log_probs = arr - np.log(np.exp(arr).sum(axis=-1, keepdims=True))

    decoder = _build_decoder(num_classes, blank_id)
    text = decoder.decode(log_probs, beam_width=beam_width)
    # char-mode output: our PUA chars concatenated (drop any separator artifacts).
    return [ord(c) - _PUA_BASE for c in text if ord(c) >= _PUA_BASE]
