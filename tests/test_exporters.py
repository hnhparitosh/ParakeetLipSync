"""Standalone smoke test for the app exporters and shape sets.

Run from the repo root:
    PYTHONPATH=src python tests/test_exporters.py
"""
from __future__ import annotations

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from parakeet_lipsync.exporters import EXPORT_FORMATS, export_as, export_papagayo_images
from parakeet_lipsync.models import PhonemeStep, RecognitionResult
from parakeet_lipsync.shape_sets import SHAPE_SETS, get_shape_set


def make_result() -> RecognitionResult:
    result = RecognitionResult()
    for shape, start, duration in [
        ("AI", 0.00, 0.12),
        ("MBP", 0.12, 0.10),
        ("FV", 0.22, 0.08),
        ("L", 0.30, 0.07),
        ("rest", 0.37, 0.13),
    ]:
        result.add_step(PhonemeStep(start, duration, shape))
    return result


def main() -> None:
    result = make_result()

    # Every target set maps known canonical shapes.
    for key, shape_set in SHAPE_SETS.items():
        for shape in ("AI", "E", "FV", "L", "MBP", "O", "U", "WQ", "etc", "rest"):
            assert shape_set.map(shape) in shape_set.shapes, (key, shape)

    # Rhubarb semantics: O -> E, U/WQ -> F, rest -> X.
    rh = get_shape_set("rhubarb")
    assert rh.map("O") == "E" and rh.map("U") == "F" and rh.map("WQ") == "F"
    assert rh.map("rest") == "rest"

    # Every text format produces parseable output.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for key, shape_set in SHAPE_SETS.items():
            for fmt, (_label, ext) in EXPORT_FORMATS.items():
                out = export_as(
                    fmt,
                    result,
                    shape_set,
                    sound_file="clip.wav",
                    fps=24,
                    rhubarb_extended="GHX",
                    name="clip",
                )
                assert out.strip(), (key, fmt)
                if ext == ".json":
                    json.loads(out)
                if ext == ".xml":
                    ET.fromstring(out)

        for key, shape_set in SHAPE_SETS.items():
            files = export_papagayo_images(result, shape_set, root / key, fps=24)
            assert files, key
            assert all(p.exists() and p.stat().st_size > 0 for p in files), key

    # Rhubarb extended downgrade: disabled G/H/X fall back to basic shapes.
    from parakeet_lipsync.exporters import export_rhubarb_json

    cues = json.loads(export_rhubarb_json(result, "clip.wav", extended=""))["mouthCues"]
    values = {c["value"] for c in cues}
    assert "G" not in values and "H" not in values and "X" not in values, values

    print("EXPORT SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
