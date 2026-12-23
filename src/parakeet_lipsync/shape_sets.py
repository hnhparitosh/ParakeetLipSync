"""Mouth-shape / phoneme-set targets supported by Rhubarb and Papagayo-NG.

The recognizer always emits the canonical Preston-Blair viseme names
``AI, E, FV, L, MBP, O, U, WQ, etc, rest``.  Exporters and the preview map those
to one of the target sets below:

* ``preston_blair``  – the app's existing 10-shape set
* ``rhubarb``       – Rhubarb A–H plus X (rest); G/H/X are optional extended shapes
* ``fleming_dobbs`` – Papagayo-NG's 11-shape set (NLTDR, TH, GK, SH, EHSZ, AA, IY, ...)
* ``cmu39``         – Papagayo-NG's CMU-39 phoneme image set (viseme-projected)

The mappings for Rhubarb/Fleming/CMU-39 come from Papagayo-NG's
``phonemes/*.json`` conversion tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
RESOURCES_DIR = PACKAGE_ROOT / "resources"
PRESTON_DIR = RESOURCES_DIR / "mouthShapes"
MOUTH_SETS_DIR = RESOURCES_DIR / "mouthSets"

#: Canonical visemes emitted by the recognizer.
CANONICAL_SHAPES = ("AI", "E", "FV", "L", "MBP", "O", "U", "WQ", "etc", "rest")

#: Extra source aliases some older results may contain.
ALIASES = {
    "closed": "MBP",
    "teeth": "FV",
    "N": "etc",  # the app has always treated N as the default/teeth-adjacent shape
}

CMU39 = (
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
)


@dataclass(frozen=True)
class ShapeSet:
    key: str
    label: str
    shapes: tuple[str, ...]
    mapping: dict[str, str]
    image_dir: Path
    image_ext: str
    papagayo_key: str | None

    def map(self, shape: str) -> str:
        """Map a canonical/alias shape to this set, with a safe rest fallback."""
        if shape in self.mapping:
            return self.mapping[shape]
        source = ALIASES.get(shape, shape)
        if source in self.shapes:
            return source
        return self.mapping.get(source, "rest")

    def reverse_map(self) -> dict[str, str]:
        """Target shape -> one canonical shape (for image fallback/debugging)."""
        out: dict[str, str] = {}
        for src in CANONICAL_SHAPES:
            out.setdefault(self.map(src), src)
        return out


PRESTON = ShapeSet(
    key="preston_blair",
    label="Preston Blair",
    shapes=CANONICAL_SHAPES,
    mapping={s: s for s in CANONICAL_SHAPES},
    image_dir=PRESTON_DIR,
    image_ext=".jpg",
    papagayo_key="preston_blair",
)

RHUBARB = ShapeSet(
    key="rhubarb",
    label="Rhubarb (A–H + X)",
    shapes=("A", "B", "C", "D", "E", "F", "G", "H", "rest"),
    mapping={
        # Rhubarb README semantics: C=open E, D=wide AI, E=slightly rounded O,
        # F=puckered U/OW/W, G=FV, H=L, X=rest.
        "AI": "D",
        "E": "C",
        "etc": "B",
        "FV": "G",
        "L": "H",
        "MBP": "A",
        "O": "E",
        "U": "F",
        "WQ": "F",
        "N": "B",
        "rest": "rest",
    },
    image_dir=MOUTH_SETS_DIR / "rhubarb",
    image_ext=".png",
    papagayo_key="rhubarb",
)

FLEMING_DOBBS = ShapeSet(
    key="fleming_dobbs",
    label="Fleming & Dobbs",
    shapes=("MBP", "NLTDR", "FV", "TH", "GK", "SH", "O", "EHSZ", "AA", "IY", "rest"),
    mapping={
        # Papagayo-NG preston_blair.json -> fleming_dobbs_phoneme_conversion
        "AI": "AA",
        "E": "EHSZ",
        "etc": "SH",
        "FV": "FV",
        "L": "NLTDR",
        "MBP": "MBP",
        "O": "O",
        "U": "O",
        "WQ": "TH",
        "N": "NLTDR",
        "rest": "rest",
    },
    image_dir=MOUTH_SETS_DIR / "fleming_dobbs",
    image_ext=".jpg",
    papagayo_key="fleming_dobbs",
)

CMU_39_SET = ShapeSet(
    key="cmu39",
    label="CMU-39 (phoneme targets)",
    shapes=(*CMU39, "rest"),
    mapping={
        # Representative CMU phone for each canonical viseme. CMU-39 is a
        # phoneme image set; recognizers emit visemes, so this is a projection.
        "AI": "AA",
        "E": "AE",
        "etc": "S",
        "FV": "F",
        "L": "L",
        "MBP": "M",
        "O": "AO",
        "U": "UH",
        "WQ": "W",
        "N": "N",
        "rest": "rest",
    },
    image_dir=MOUTH_SETS_DIR / "cmu39",
    image_ext=".png",
    papagayo_key="CMU_39",
)

SHAPE_SETS: dict[str, ShapeSet] = {
    s.key: s for s in (PRESTON, RHUBARB, FLEMING_DOBBS, CMU_39_SET)
}
SHAPE_SET_LABELS: dict[str, str] = {s.key: s.label for s in SHAPE_SETS.values()}


def get_shape_set(key: str) -> ShapeSet:
    return SHAPE_SETS.get(key, PRESTON)


def default_shape_set() -> ShapeSet:
    return PRESTON


#: Rhubarb alphabetic -> Preston Blair names (from Rhubarb README).
RHUBARB_TO_PRESTON = {
    "A": "MBP",
    "B": "etc",
    "C": "E",
    "D": "AI",
    "E": "O",
    "F": "U",
    "G": "FV",
    "H": "L",
    "X": "rest",
    "rest": "rest",
}
