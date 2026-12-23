"""Phoneme vocabulary contract for the LipSync CTC model.

Single source of truth for the phoneme inventory and the symbol<->id mapping.
Generates and validates:
  - vocab/phoneme_vocab.json   (CTC class indices; <blank>=0, <unk> last)
  - vocab/viseme_map.json      (ARPABET -> Preston-Blair, via ARPABET->IPA->PB)

Inputs:
  - vocab/arpabet_ipa.json         (hand-authored ARPABET -> IPA bridge)
  - ../../src/parakeet_lipsync/resources/vocab/ipa_preston_blair.json
                                   (IPA -> Preston-Blair map)

Run (from repo root):
  python -m train.preprocessing.vocab build
  python -m train.preprocessing.vocab validate
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# CMU 39-phone ARPABET inventory (no stress). Order defines CTC class ids.
CMU_PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]

BLANK = "<blank>"
UNK = "<unk>"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VOCAB_DIR = _REPO_ROOT / "train" / "vocab"
_ARPABET_IPA_PATH = _VOCAB_DIR / "arpabet_ipa.json"
_IPA_PB_PATH = _REPO_ROOT / "src" / "parakeet_lipsync" / "resources" / "vocab" / "ipa_preston_blair.json"
_VOCAB_PATH = _VOCAB_DIR / "phoneme_vocab.json"
_VISEME_PATH = _VOCAB_DIR / "viseme_map.json"

_STRESS_RE = re.compile(r"\d+$")


def strip_stress(phone: str) -> str:
    """Strip trailing ARPABET stress digit(s): 'IY0' -> 'IY'."""
    return _STRESS_RE.sub("", phone.strip()).upper()


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: object) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_vocab() -> dict:
    """Build the CTC class index map: <blank>=0, phonemes, <unk> last."""
    symbols = [BLANK, *CMU_PHONEMES, UNK]
    return {
        "blank_id": 0,
        "unk_id": len(symbols) - 1,
        "num_classes": len(symbols),
        "symbols": symbols,
    }


def build_viseme_map() -> dict:
    """Compose ARPABET -> IPA -> Preston-Blair into ARPABET -> Preston-Blair."""
    arpabet_ipa = _read_json(_ARPABET_IPA_PATH)
    ipa_pb = _read_json(_IPA_PB_PATH)
    viseme: dict[str, str] = {}
    missing: list[str] = []
    for phone in CMU_PHONEMES:
        ipa = arpabet_ipa.get(phone)
        if ipa is None or ipa not in ipa_pb:
            missing.append(phone)
            continue
        viseme[phone] = ipa_pb[ipa]
    if missing:
        raise ValueError(f"No ARPABET->IPA->Preston-Blair mapping for: {missing}")
    # Silence / CTC blank renders as the neutral rest shape.
    viseme[BLANK] = "rest"
    return viseme


def build() -> None:
    _write_json(_VOCAB_PATH, build_vocab())
    _write_json(_VISEME_PATH, build_viseme_map())
    print(f"Wrote {_VOCAB_PATH}")
    print(f"Wrote {_VISEME_PATH}")


def validate() -> None:
    vocab = _read_json(_VOCAB_PATH)
    viseme = _read_json(_VISEME_PATH)
    assert vocab["symbols"][0] == BLANK and vocab["blank_id"] == 0
    assert vocab["symbols"][-1] == UNK
    assert vocab["num_classes"] == len(vocab["symbols"]) == len(CMU_PHONEMES) + 2
    for phone in CMU_PHONEMES:
        assert phone in viseme, f"missing viseme for {phone}"
    print(
        f"OK: {vocab['num_classes']} classes "
        f"({len(CMU_PHONEMES)} phonemes + blank + unk), "
        f"{len({v for k, v in viseme.items() if k != BLANK})} distinct visemes."
    )


# --- runtime helpers used by later phases ---

def load_vocab(path: Path | str = _VOCAB_PATH) -> dict:
    return _read_json(Path(path))


def symbol_to_id(vocab: dict) -> dict[str, int]:
    return {sym: i for i, sym in enumerate(vocab["symbols"])}


def encode(phones: list[str], vocab: dict) -> list[int]:
    """Map a sequence of ARPABET phones (any stress) to CTC class ids."""
    s2i = symbol_to_id(vocab)
    unk = vocab["unk_id"]
    return [s2i.get(strip_stress(p), unk) for p in phones]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build()
    elif cmd == "validate":
        validate()
    else:
        print(f"Unknown command: {cmd!r} (use 'build' or 'validate')")
        sys.exit(1)
