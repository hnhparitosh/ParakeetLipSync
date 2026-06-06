"""Minimal Praat TextGrid reader for MFA output (Phase 2).

Montreal Forced Aligner emits long-format `.TextGrid` files with two interval
tiers, `words` and `phones`. We only need the `phones` tier (xmin/xmax/text per
interval). Rather than depend on `praatio`/`textgrid`, this parses the long
format MFA always writes with a small regex scanner.

Long format looks like:

    File type = "ooTextFile"
    Object class = "TextGrid"

    xmin = 0
    xmax = 3.12
    tiers? <exists>
    size = 2
    item []:
        item [1]:
            class = "IntervalTier"
            name = "words"
            ...
        item [2]:
            class = "IntervalTier"
            name = "phones"
            intervals: size = 42
            intervals [1]:
                xmin = 0
                xmax = 0.12
                text = "sil"
            ...
"""

from __future__ import annotations

import re
from pathlib import Path

Interval = tuple[float, float, str]  # (xmin, xmax, text)

_NAME_RE = re.compile(r'name\s*=\s*"([^"]*)"')
_CLASS_RE = re.compile(r'class\s*=\s*"([^"]*)"')
_XMIN_RE = re.compile(r"xmin\s*=\s*([0-9.eE+-]+)")
_XMAX_RE = re.compile(r"xmax\s*=\s*([0-9.eE+-]+)")
_TEXT_RE = re.compile(r'text\s*=\s*"((?:[^"\\]|\\.)*)"')
_INTERVAL_HDR_RE = re.compile(r"intervals\s*\[\d+\]\s*:")
_ITEM_HDR_RE = re.compile(r"item\s*\[\d+\]\s*:")


def _unescape(text: str) -> str:
    return text.replace('\\"', '"').strip()


def parse_textgrid(path: str | Path) -> dict[str, list[Interval]]:
    """Parse a long-format TextGrid into {tier_name: [(xmin, xmax, text), ...]}.

    Only interval tiers are returned; point tiers (MFA emits none) are ignored.
    Robust to the indentation/spacing MFA produces.
    """
    text = Path(path).read_text(encoding="utf-8")
    tiers: dict[str, list[Interval]] = {}

    # Split the file into per-tier blocks at each `item [n]:` header.
    item_starts = [m.start() for m in _ITEM_HDR_RE.finditer(text)]
    if not item_starts:
        return tiers
    bounds = item_starts + [len(text)]
    for i in range(len(item_starts)):
        block = text[bounds[i] : bounds[i + 1]]
        cls = _CLASS_RE.search(block)
        if not cls or cls.group(1) != "IntervalTier":
            continue
        name_m = _NAME_RE.search(block)
        name = name_m.group(1) if name_m else f"tier_{i}"
        tiers[name] = _parse_intervals(block)
    return tiers


def _parse_intervals(block: str) -> list[Interval]:
    intervals: list[Interval] = []
    starts = [m.start() for m in _INTERVAL_HDR_RE.finditer(block)]
    bounds = starts + [len(block)]
    for i in range(len(starts)):
        chunk = block[bounds[i] : bounds[i + 1]]
        xmin = _XMIN_RE.search(chunk)
        xmax = _XMAX_RE.search(chunk)
        txt = _TEXT_RE.search(chunk)
        if xmin and xmax and txt is not None:
            intervals.append(
                (float(xmin.group(1)), float(xmax.group(1)), _unescape(txt.group(1)))
            )
    return intervals


def phone_tier(path: str | Path, tier_name: str = "phones") -> list[Interval]:
    """Return the `phones` interval tier (falls back to the last interval tier)."""
    tiers = parse_textgrid(path)
    if tier_name in tiers:
        return tiers[tier_name]
    if not tiers:
        return []
    # MFA always names it "phones"; fall back defensively to the last tier.
    return list(tiers.values())[-1]
