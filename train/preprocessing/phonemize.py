"""Text -> ARPABET via g2p_en (stress stripped).

Used for text-only corpora (e.g. Common Voice, LibriTTS) when we need phoneme
sequences directly, and for validating that a transcript's phones are covered by
the CMU-39 vocabulary. MFA-aligned corpora still use the word transcripts for
alignment; this module is the text->phone bridge.

`g2p_en` emits CMU ARPABET directly (preferred over phonemizer+espeak, which
emits IPA and is painful on Windows).

NLTK data needed by g2p_en:
    averaged_perceptron_tagger_eng
    cmudict
    (punkt_tab is used by some NLTK tokenizers)

Run once:
    python -m train.preprocessing.phonemize --download-nltk

Then:
    python -m train.preprocessing.phonemize "Hello world"
"""

from __future__ import annotations

import argparse
import re
import sys
from functools import lru_cache

from train.preprocessing.vocab import encode, load_vocab, strip_stress

#: ARPABET-ish token, optionally with a stress digit. Punctuation/words from
#: g2p_en are filtered out.
_PHONE_RE = re.compile(r"^[A-Z]+[0-2]?$")


def download_nltk_data() -> None:
    """Fetch the NLTK resources g2p_en needs (idempotent)."""
    import nltk

    for package in ("averaged_perceptron_tagger_eng", "cmudict", "punkt_tab"):
        nltk.download(package, quiet=True)


@lru_cache(maxsize=1)
def _g2p():
    from g2p_en import G2p

    return G2p()


def text_to_phones(text: str, strip: bool = True) -> list[str]:
    """English text -> CMU ARPABET phones (optionally stress-stripped)."""
    phones: list[str] = []
    for token in _g2p()(text):
        token = token.strip()
        if not _PHONE_RE.match(token):
            continue
        phones.append(strip_stress(token) if strip else token)
    return phones


def text_to_ids(text: str, vocab: dict | None = None) -> list[int]:
    """English text -> CTC class ids in the CMU-39 vocabulary."""
    vocab = vocab if vocab is not None else load_vocab()
    return encode(text_to_phones(text), vocab)


def phone_coverage(text: str, vocab: dict | None = None) -> tuple[int, int]:
    """Return (unknown_phone_count, total_phone_count) for a transcript."""
    vocab = vocab if vocab is not None else load_vocab()
    ids = text_to_ids(text, vocab)
    unk = vocab["unk_id"]
    return sum(1 for i in ids if i == unk), len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Text -> ARPABET phones (g2p_en).")
    parser.add_argument("text", nargs="*", help="text to phonemize (default: stdin)")
    parser.add_argument("--file", help="read text from a file instead")
    parser.add_argument("--download-nltk", action="store_true", help="fetch NLTK data and exit")
    parser.add_argument("--ids", action="store_true", help="print vocabulary ids instead of phones")
    args = parser.parse_args()

    if args.download_nltk:
        download_nltk_data()
        return

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = " ".join(args.text) if args.text else sys.stdin.read()
    if args.ids:
        vocab = load_vocab()
        print(" ".join(str(i) for i in text_to_ids(text, vocab)))
        print(f"# coverage: {phone_coverage(text, vocab)}", file=sys.stderr)
    else:
        print(" ".join(text_to_phones(text)))


if __name__ == "__main__":
    main()
