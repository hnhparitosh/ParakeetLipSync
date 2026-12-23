"""Animation-target exporters for Rhubarb and Papagayo-NG formats.

All exporters take a canonical `RecognitionResult` (Preston-Blair visemes) and
map it to the requested shape set. Rhubarb formats always use Rhubarb A–H/X
letters; Papagayo formats use the selected phoneme set.

Formats implemented from the tools' own docs/source:

Rhubarb Lip Sync 1.13
  * TSV, XML, JSON (``mouthCues``), Moho/OpenToonz DAT
  * G/H/X extended shapes, optional Preston-Blair names in DAT
Papagayo-NG
  * Moho DAT, ALELO timing TXT, voice JSON, image sequence
  * project PGO (classic text) and PG2 (JSON)
"""

from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from parakeet_lipsync.models import RecognitionResult
from parakeet_lipsync.shape_sets import (
    PRESTON,
    RHUBARB,
    RHUBARB_TO_PRESTON,
    ShapeSet,
)

Span = tuple[str, float, float]  # (shape, start_seconds, end_seconds)

#: Text export formats and their recommended file extensions.
EXPORT_FORMATS: dict[str, tuple[str, str]] = {
    "text": ("Parakeet text (.txt)", ".txt"),
    "rhubarb_tsv": ("Rhubarb TSV (.tsv)", ".tsv"),
    "rhubarb_xml": ("Rhubarb XML (.xml)", ".xml"),
    "rhubarb_json": ("Rhubarb JSON (.json)", ".json"),
    "rhubarb_dat": ("Rhubarb DAT / Moho (.dat)", ".dat"),
    "rhubarb_dat_preston": ("Rhubarb DAT, Preston names (.dat)", ".dat"),
    "papagayo_moho": ("Papagayo Moho DAT (.dat)", ".dat"),
    "papagayo_alelo": ("Papagayo ALELO timing (.txt)", ".txt"),
    "papagayo_json": ("Papagayo voice JSON (.json)", ".json"),
    "papagayo_pgo": ("Papagayo project (.pgo)", ".pgo"),
    "papagayo_pg2": ("Papagayo-NG project (.pg2)", ".pg2"),
}

IMAGE_EXPORT = ("Papagayo image sequence (directory)", "")


def _clamp_spans(steps: list[Span], total: float) -> list[Span]:
    out: list[Span] = []
    cursor = 0.0
    for shape, start, end in steps:
        start = max(0.0, min(float(start), total))
        end = max(start, min(float(end), total))
        if end <= start:
            continue
        if start > cursor + 1e-6:
            out.append(("rest", cursor, start))
        if out and out[-1][0] == shape and abs(out[-1][2] - start) < 1e-6:
            out[-1] = (shape, out[-1][1], end)
        else:
            out.append((shape, start, end))
        cursor = max(cursor, end)
    if cursor < total - 1e-6:
        out.append(("rest", cursor, total))
    return out


def _rhubarb_letter(shape: str, extended: str) -> str:
    if shape == "rest":
        return "X" if "X" in extended else "A"
    if shape == "G" and "G" not in extended:
        return "B"
    if shape == "H" and "H" not in extended:
        return "C"
    return shape


def mapped_spans(
    result: RecognitionResult,
    shape_set: ShapeSet,
    rhubarb_extended: str | None = None,
) -> list[Span]:
    """Result -> target shape spans, merged and gap-filled to [0, duration]."""
    steps = sorted(result.steps, key=lambda s: s.start_time)
    total = max((s.end_time for s in steps), default=0.0)
    raw: list[Span] = []
    for step in steps:
        shape = shape_set.map(step.mouth_shape)
        if shape_set.key == "rhubarb" and rhubarb_extended is not None:
            shape = _rhubarb_letter(shape, rhubarb_extended)
        raw.append((shape, step.start_time, step.end_time))
    spans = _clamp_spans(raw, total)
    rest_shape = "rest"
    if shape_set.key == "rhubarb" and rhubarb_extended is not None:
        rest_shape = _rhubarb_letter("rest", rhubarb_extended)
    return [(rest_shape if s == "rest" else s, a, b) for s, a, b in spans]


def _duration(result: RecognitionResult) -> float:
    return round(max((s.end_time for s in result.steps), default=0.0), 2)


# ---------------------------------------------------------------------------
# Rhubarb
# ---------------------------------------------------------------------------

def export_rhubarb_tsv(result: RecognitionResult, extended: str = "GHX") -> str:
    """Rhubarb TSV: timestamp<TAB>shape, first at 0.00, final closed at end."""
    spans = mapped_spans(result, RHUBARB, extended)
    if not spans:
        return f"0.00\t{'X' if 'X' in extended else 'A'}\n"
    duration = _duration(result)
    lines: list[tuple[float, str]] = []
    for i, (shape, start, _end) in enumerate(spans):
        lines.append((0.0 if i == 0 else round(start, 2), shape))
    lines.append((duration, "X" if "X" in extended else "A"))
    # Collapse duplicate timestamps while keeping the later value.
    dedup: list[tuple[float, str]] = []
    for t, shape in lines:
        if dedup and abs(dedup[-1][0] - t) < 1e-9:
            dedup[-1] = (t, shape)
        else:
            dedup.append((t, shape))
    return "\n".join(f"{t:.2f}\t{shape}" for t, shape in dedup) + "\n"


def export_rhubarb_xml(
    result: RecognitionResult,
    sound_file: str = "",
    extended: str = "GHX",
) -> str:
    spans = mapped_spans(result, RHUBARB, extended)
    duration = _duration(result)
    root = ET.Element("rhubarbResult")
    metadata = ET.SubElement(root, "metadata")
    ET.SubElement(metadata, "soundFile").text = sound_file
    ET.SubElement(metadata, "duration").text = f"{duration:.2f}"
    cues = ET.SubElement(root, "mouthCues")
    for shape, start, end in spans:
        cue = ET.SubElement(cues, "mouthCue", start=f"{start:.2f}", end=f"{end:.2f}")
        cue.text = shape
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + body + "\n"


def export_rhubarb_json(
    result: RecognitionResult,
    sound_file: str = "",
    extended: str = "GHX",
) -> str:
    spans = mapped_spans(result, RHUBARB, extended)
    payload = {
        "metadata": {"soundFile": sound_file, "duration": _duration(result)},
        "mouthCues": [
            {"start": round(start, 2), "end": round(end, 2), "value": shape}
            for shape, start, end in spans
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _frame_shape_at(spans: list[Span], t: float) -> str:
    for shape, start, end in spans:
        if start <= t < end:
            return shape
    return spans[-1][0] if spans else "rest"


def _moho_dat(
    spans: list[Span],
    duration: float,
    fps: int,
    name_map=None,
) -> str:
    total_frames = max(1, math.ceil(duration * fps))
    lines = ["MohoSwitch1"]
    for i in range(total_frames):
        shape = _frame_shape_at(spans, i / fps)
        if name_map is not None:
            shape = name_map.get(shape, shape)
        lines.append(f"{i + 1} {shape}")
    return "\n".join(lines) + "\n"


def export_rhubarb_dat(
    result: RecognitionResult,
    fps: int = 24,
    extended: str = "GHX",
    use_preston: bool = False,
) -> str:
    spans = mapped_spans(result, RHUBARB, extended)
    name_map = RHUBARB_TO_PRESTON if use_preston else None
    return _moho_dat(spans, _duration(result), fps, name_map)


# ---------------------------------------------------------------------------
# Papagayo-NG
# ---------------------------------------------------------------------------

def _papagayo_voice(
    result: RecognitionResult,
    shape_set: ShapeSet,
    sound_file: str,
    fps: int,
    name: str,
) -> dict:
    spans = mapped_spans(result, shape_set)
    duration = _duration(result)
    start_frame = round(spans[0][1] * fps) if spans else 0
    end_frame = round(duration * fps)
    phonemes = [
        {"id": i, "text": shape, "frame": round(start * fps), "tags": []}
        for i, (shape, start, _end) in enumerate(spans)
    ]
    used: list[str] = []
    for p in phonemes:
        if p["text"] not in used:
            used.append(p["text"])
    phrase = {
        "id": 0,
        "text": "",
        "start_frame": start_frame,
        "end_frame": end_frame,
        "tags": [],
        "words": [
            {
                "id": 0,
                "text": "",
                "start_frame": start_frame,
                "end_frame": end_frame,
                "tags": [],
                "phonemes": phonemes,
            }
        ],
    }
    return {
        "name": name,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "text": "",
        "num_children": 2 + len(phonemes),  # phrase + word + phonemes
        "phonemes_set": shape_set.papagayo_key,
        "phrases": [phrase],
        "used_phonemes": used,
    }


def export_papagayo_json(
    result: RecognitionResult,
    shape_set: ShapeSet,
    sound_file: str = "",
    fps: int = 24,
    name: str = "Parakeet",
) -> str:
    voice = _papagayo_voice(result, shape_set, sound_file, fps, name)
    voice.pop("phonemes_set", None)
    voice["fps"] = fps
    return json.dumps(voice, indent=2, ensure_ascii=False) + "\n"


def export_papagayo_pg2(
    result: RecognitionResult,
    shape_set: ShapeSet,
    sound_file: str = "",
    fps: int = 24,
    name: str = "Parakeet",
) -> str:
    voice = _papagayo_voice(result, shape_set, sound_file, fps, name)
    voice.pop("phonemes_set", None)
    payload = {
        "version": 2,
        "sound_path": sound_file,
        "fps": fps,
        "sound_duration": round(_duration(result) * fps),
        "num_voices": 1,
        "phoneme_set": shape_set.papagayo_key or "preston_blair",
        "voices": [voice],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def export_papagayo_pgo(
    result: RecognitionResult,
    shape_set: ShapeSet,
    sound_file: str = "",
    fps: int = 24,
    name: str = "Parakeet",
) -> str:
    voice = _papagayo_voice(result, shape_set, sound_file, fps, name)
    lines = [
        "lipsync version 1",
        sound_file,
        str(fps),
        str(round(_duration(result) * fps)),
        "1",
        f"\t{name}",
        "\t",
        "\t1",
    ]
    phrase = voice["phrases"][0]
    word = phrase["words"][0]
    lines.extend(
        [
            f"\t\t{phrase['text']}",
            f"\t\t{phrase['start_frame']}",
            f"\t\t{phrase['end_frame']}",
            "\t\t1",
            f"\t\t\t{word['text']} {word['start_frame']} {word['end_frame']} {len(word['phonemes'])}",
        ]
    )
    for ph in word["phonemes"]:
        lines.append(f"\t\t\t\t{ph['frame']} {ph['text']}")
    return "\n".join(lines) + "\n"


def export_papagayo_alelo(
    result: RecognitionResult,
    shape_set: ShapeSet,
    fps: int = 24,
) -> str:
    """Generic ALELO timing file: start_frame end_frame shape.

    Papagayo-NG's native ALELO export uses the language dictionary to emit
    language-specific phoneme codes; this app has no language dictionary, so it
    emits the selected shape/phoneme names over the same frame ranges.
    """
    spans = mapped_spans(result, shape_set)
    lines = []
    for shape, start, end in spans:
        first = round(start * fps)
        last = max(first, round(end * fps) - 1)
        lines.append(f"{first} {last} {shape}")
    return "\n".join(lines) + "\n"


def export_papagayo_moho(
    result: RecognitionResult,
    shape_set: ShapeSet,
    fps: int = 24,
) -> str:
    spans = mapped_spans(result, shape_set)
    return _moho_dat(spans, _duration(result), fps)


def export_papagayo_images(
    result: RecognitionResult,
    shape_set: ShapeSet,
    out_dir: str | Path,
    fps: int = 24,
) -> list[Path]:
    """Copy one image per shape span, named like Papagayo (``000000MBP.jpg``)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spans = mapped_spans(result, shape_set)
    reverse = shape_set.reverse_map()
    written: list[Path] = []
    for shape, start, _end in spans:
        src = shape_set.image_dir / f"{shape}{shape_set.image_ext}"
        if not src.exists():
            fallback_shape = reverse.get(shape, "rest")
            src = PRESTON.image_dir / f"{fallback_shape}.jpg"
        if not src.exists():
            src = PRESTON.image_dir / "rest.jpg"
        if not src.exists():
            continue
        dst = out / f"{round(start * fps):06d}{shape}{src.suffix}"
        shutil.copy2(src, dst)
        written.append(dst)
    return written


def export_text(result: RecognitionResult, shape_set: ShapeSet | None = None) -> str:
    spans = mapped_spans(result, shape_set or PRESTON)
    return "\n".join(
        f"{start:.4f} {end - start:.4f} {shape}" for shape, start, end in spans
    )


def export_as(
    fmt: str,
    result: RecognitionResult,
    shape_set: ShapeSet,
    sound_file: str = "",
    fps: int = 24,
    rhubarb_extended: str = "GHX",
    name: str = "Parakeet",
) -> str:
    """Return the text for a file-based export format."""
    if fmt == "text":
        return export_text(result, shape_set)
    if fmt == "rhubarb_tsv":
        return export_rhubarb_tsv(result, rhubarb_extended)
    if fmt == "rhubarb_xml":
        return export_rhubarb_xml(result, sound_file, rhubarb_extended)
    if fmt == "rhubarb_json":
        return export_rhubarb_json(result, sound_file, rhubarb_extended)
    if fmt == "rhubarb_dat":
        return export_rhubarb_dat(result, fps, rhubarb_extended, use_preston=False)
    if fmt == "rhubarb_dat_preston":
        return export_rhubarb_dat(result, fps, rhubarb_extended, use_preston=True)
    if fmt == "papagayo_moho":
        return export_papagayo_moho(result, shape_set, fps)
    if fmt == "papagayo_alelo":
        return export_papagayo_alelo(result, shape_set, fps)
    if fmt == "papagayo_json":
        return export_papagayo_json(result, shape_set, sound_file, fps, name)
    if fmt == "papagayo_pgo":
        return export_papagayo_pgo(result, shape_set, sound_file, fps, name)
    if fmt == "papagayo_pg2":
        return export_papagayo_pg2(result, shape_set, sound_file, fps, name)
    raise ValueError(f"Unknown export format: {fmt}")
