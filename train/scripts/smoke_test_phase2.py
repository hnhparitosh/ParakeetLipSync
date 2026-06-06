"""Phase 2 smoke test: TextGrid parse, alignment, boundary error, beam decode.

Pure-logic checks (no GPU, no datasets). Beam search needs `pyctcdecode`; if it
isn't installed the beam check is skipped rather than failing.

Run (from repo root):  uv run --project train python -m train.scripts.smoke_test_phase2
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from train.preprocessing.prepare_aligned import _intervals_to_phones, normalize_mfa_phone
from train.preprocessing.textgrid import parse_textgrid, phone_tier
from train.preprocessing.vocab import load_vocab
from train.training.metrics import align_sequences, boundary_abs_errors

# --- 1. TextGrid parsing (MFA long format) ---------------------------------
_TG = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 0.5
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 0.5
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = "hi"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 0.5
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.1
            text = "sil"
        intervals [2]:
            xmin = 0.1
            xmax = 0.3
            text = "HH"
        intervals [3]:
            xmin = 0.3
            xmax = 0.5
            text = "AY1"
"""

with tempfile.TemporaryDirectory() as d:
    tg_path = Path(d) / "hi.TextGrid"
    tg_path.write_text(_TG, encoding="utf-8")
    tiers = parse_textgrid(tg_path)
    assert set(tiers) == {"words", "phones"}, tiers.keys()
    phones_tier = phone_tier(tg_path)
    assert len(phones_tier) == 3
    assert phones_tier[1] == (0.1, 0.3, "HH"), phones_tier[1]
print("textgrid parse ok")

# --- 2. MFA phone normalization (silence dropped, stress stripped) ---------
assert normalize_mfa_phone("sil") is None
assert normalize_mfa_phone("sp") is None
assert normalize_mfa_phone("spn") is None
assert normalize_mfa_phone("AY1") == "AY"
phones, spans = _intervals_to_phones(phones_tier)
assert phones == ["HH", "AY"], phones
assert spans == [[0.1, 0.3], [0.3, 0.5]], spans
print(f"phone normalize ok: {phones} {spans}")

# --- 3. Sequence alignment + boundary error --------------------------------
ref = ["HH", "AY", "L", "OW"]
hyp = ["HH", "AY", "OW"]            # L deleted
ops = align_sequences(ref, hyp)
assert [o[0] for o in ops] == ["equal", "equal", "del", "equal"], ops

ref_spans = [[0.0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]
hyp_spans = [[0.02, 0.1], [0.12, 0.2], [0.33, 0.4]]   # OW aligns to ref OW
errs = boundary_abs_errors(ref, ref_spans, hyp, hyp_spans)
# paired phones: HH(|0.02-0.0|), AY(|0.12-0.1|), OW(|0.33-0.3|) -> L (del) skipped
assert len(errs) == 3, errs
assert abs(errs[0] - 0.02) < 1e-9 and abs(errs[2] - 0.03) < 1e-9, errs
print(f"alignment + boundary error ok: {[round(e, 3) for e in errs]}")

# --- 4. Beam decode (optional: needs pyctcdecode) --------------------------
try:
    import numpy as np

    from train.models.decoder import beam_decode_ids, decode_ids

    vocab = load_vocab()
    s2i = {s: i for i, s in enumerate(vocab["symbols"])}
    n = vocab["num_classes"]
    # Build clean per-frame logits: blank, HH HH, AY AY, blank
    frame_seq = [0, s2i["HH"], s2i["HH"], s2i["AY"], s2i["AY"], 0]
    logits = np.full((len(frame_seq), n), -10.0, dtype="float32")
    for t, cls in enumerate(frame_seq):
        logits[t, cls] = 10.0
    beam_ids = beam_decode_ids(logits, n, blank_id=0, beam_width=25)
    assert beam_ids == decode_ids(frame_seq), (beam_ids, decode_ids(frame_seq))
    print(f"beam decode ok: {[vocab['symbols'][i] for i in beam_ids]}")
except ImportError:
    print("beam decode skipped (pyctcdecode not installed)")

print("\nPHASE 2 SMOKE TEST PASSED")
