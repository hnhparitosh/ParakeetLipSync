"""Shared mouth-shape timeline post-processing.

Both recognizers (Allosaurus IPA, custom Whisper-CTC ARPAbet) emit
``(shape, start, end)`` spans. This module turns them into an animation-ready
timeline with one consistent rule set, so backend A/B comparisons are meaningful:

  1. Merge adjacent equal shapes.
  2. Enforce a minimum shape duration by merging short shapes into their
     neighbour (prevents 20 ms flicker; measured on the Whisper-CTC backend:
     5.3 -> 4.1 mouth-shape changes/second).
  3. Fill gaps between shapes (and before/after the first/last shape) with
     ``rest`` so every frame of the clip has a mouth shape. The UI already
     falls back to ``rest`` for gaps; the Moho timesheet export did NOT, so
     uncovered frames were simply missing.

IPA lookup for the Allosaurus backend also lives here:
``ipa_to_shape`` falls back to the base symbol when the emitted IPA carries
diacritics Allosaurus likes to add (``lʲ pʲ tʲ s̪ ɾ ɴ ʏ tʂ ...``). Without this,
~30 % of Allosaurus phones on real speech silently became ``rest`` (closed
mouth) because they were absent from ``ipa_preston_blair.json``.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IPA_MAP = REPO_ROOT / "ipa_preston_blair.json"

#: Preston-Blair mouth shapes (+ "N" used by some sprite packs, + "rest").
KNOWN_SHAPES = {"AI", "E", "FV", "L", "MBP", "O", "U", "WQ", "etc", "rest", "N"}

#: Mouth shapes shorter than this are merged into a neighbour (seconds).
DEFAULT_MIN_SHAPE_DURATION = 0.07


# ---------------------------------------------------------------------------
# (shape, start, end) timeline construction
# ---------------------------------------------------------------------------

def merge_adjacent(spans: Sequence[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Collapse consecutive spans with the same shape into one."""
    out: list[tuple[str, float, float]] = []
    for shape, start, end in spans:
        if out and out[-1][0] == shape and end > start:
            out[-1] = (shape, out[-1][1], max(out[-1][2], end))
        else:
            out.append((shape, start, end))
    return out


def floor_short_shapes(
    spans: Sequence[tuple[str, float, float]],
    min_duration: float = DEFAULT_MIN_SHAPE_DURATION,
) -> list[tuple[str, float, float]]:
    """Merge shapes shorter than ``min_duration`` into their neighbour.

    Short shapes are animation flicker, not information. Each too-short shape
    is folded into whichever adjacent span is longer (prefer the previous one),
    keeping the timeline contiguous and monotone.
    """
    if min_duration <= 0 or not spans:
        return [(s[0], s[1], s[2]) for s in spans]
    out: list[tuple[str, float, float]] = [(s[0], s[1], s[2]) for s in spans]
    i = 0
    while i < len(out):
        _shape, start, end = out[i]
        if end - start >= min_duration:
            i += 1
            continue
        # Too short: merge into the longer neighbour (prefer previous).
        prev = out[i - 1] if i > 0 else None
        nxt = out[i + 1] if i + 1 < len(out) else None
        if prev is None and nxt is None:
            break  # single-span timeline; leave it
        if nxt is not None and (prev is None or (nxt[2] - nxt[1]) > (prev[2] - prev[1])):
            out[i + 1] = (nxt[0], start, nxt[2])
            out.pop(i)
        else:
            out[i - 1] = (prev[0], prev[1], end)  # type: ignore[index]
            out.pop(i)
        # stay at i: the merged neighbour may itself still be short
    return out


def fill_gaps(
    spans: Sequence[tuple[str, float, float]],
    total_duration: float,
    rest: str = "rest",
) -> list[tuple[str, float, float]]:
    """Insert ``rest`` spans for uncovered time, clamped to [0, total_duration]."""
    out: list[tuple[str, float, float]] = []
    cursor = 0.0
    for shape, start, end in spans:
        start = max(0.0, min(start, total_duration))
        end = max(start, min(end, total_duration))
        if start > cursor + 1e-6:
            out.append((rest, cursor, start))
        if out and out[-1][0] == shape and abs(out[-1][2] - start) < 1e-6:
            out[-1] = (shape, out[-1][1], end)
        else:
            out.append((shape, start, end))
        cursor = end
    if cursor < total_duration - 1e-6:
        out.append((rest, cursor, total_duration))
    return out


def build_shape_timeline(
    spans: Iterable[tuple[str, float, float]],
    total_duration: float,
    min_duration: float = DEFAULT_MIN_SHAPE_DURATION,
    merge: bool = True,
) -> list[tuple[str, float, float]]:
    """Raw ``(shape, start, end)`` spans -> final animation timeline."""
    clean = [
        (str(shape), float(start), float(end))
        for shape, start, end in spans
        if str(shape) in KNOWN_SHAPES and float(end) > float(start)
    ]
    if not clean:
        return [("rest", 0.0, max(0.0, total_duration))] if total_duration > 0 else []
    clean.sort(key=lambda s: s[1])
    if merge:
        clean = merge_adjacent(clean)
        clean = floor_short_shapes(clean, min_duration)
        clean = fill_gaps(clean, total_duration)
        # Gap-fill can create sub-minimum 'rest' slivers between shapes; smooth
        # again so the floor holds on the final timeline too.
        clean = merge_adjacent(clean)
        clean = floor_short_shapes(clean, min_duration)
        clean = merge_adjacent(clean)
    return fill_gaps(clean, total_duration) if not merge else clean


# ---------------------------------------------------------------------------
# IPA -> mouth shape (Allosaurus backend)
# ---------------------------------------------------------------------------

# Unicode ranges stripped when a symbol is not in the map: IPA combining
# diacritics + modifier letters (aspiration, palatalisation, dentalization,
# devoicing, length ...). Stripping them recovers the base phone, which is
# what the mouth shape depends on anyway.
_MODIFIER_RE = re.compile(
    "[\u0300-\u036f\u02b0-\u02ff\ua700-\ua71f\u1d2c-\u1d6a]"
)


def _base_symbol(symbol: str) -> str:
    """Strip IPA modifiers/diacritics: 'lʲ'->'l', 'b̞'->'b', 'oː'->'o'."""
    stripped = _MODIFIER_RE.sub("", unicodedata.normalize("NFC", symbol))
    return stripped or symbol


def load_ipa_map(path: Path | None = None) -> dict[str, str]:
    with open(path or DEFAULT_IPA_MAP, encoding="utf-8") as f:
        return json.load(f)


def ipa_to_shape(symbol: str, ipa_map: dict[str, str]) -> str:
    """IPA symbol -> Preston-Blair shape, with graceful fallbacks.

    Order: exact match -> modifiers stripped -> first-character base ->
    'rest' (and a one-line warning, so unknown coverage is visible instead
    of silently closing the mouth).
    """
    if symbol in ipa_map:
        return ipa_map[symbol]
    base = _base_symbol(symbol)
    if base != symbol and base in ipa_map:
        return ipa_map[base]
    if len(base) > 1 and base[0] in ipa_map:  # diphthongs like 'uə' -> 'u'
        return ipa_map[base[0]]
    print(
        f"[parakeet] warning: unknown IPA symbol {symbol!r} -> 'rest' "
        f"(extend ipa_preston_blair.json)",
        file=sys.stderr,
    )
    return "rest"


# ---------------------------------------------------------------------------
# CTC frame segments -> (shape, start, end) with midpoint boundaries
# ---------------------------------------------------------------------------

def segments_midpoint_spans(
    segments: Sequence[tuple[int, int, int]],
    shape_of_token,
    frame_duration: float,
    total_frames: int,
) -> list[tuple[str, float, float]]:
    """CTC segments -> shape spans with peak-midpoint boundaries.

    Phone-CTC argmax emits 1-2-frame spikes (measured: 72 % of phones are a
    single 20 ms frame, on a SOTA model as much as ours), so segment extents
    are useless as durations. Take each segment's centre as its anchor and
    put the boundary between adjacent anchors at their midpoint — the classic
    lip-sync fix (Rhubarb/Papagayo do the equivalent at frame level).
    """
    if not segments:
        return []
    centers = [(s + e - 1) / 2.0 for _, s, e in segments]
    end_time = total_frames * frame_duration
    spans: list[tuple[str, float, float]] = []
    for i, (tok, start_f, end_f) in enumerate(segments):
        start = 0.0 if i == 0 else (centers[i - 1] + centers[i]) / 2.0 * frame_duration
        end = end_time if i == len(segments) - 1 else (centers[i] + centers[i + 1]) / 2.0 * frame_duration
        spans.append((shape_of_token(tok), start, max(start + frame_duration, end)))
    return spans
