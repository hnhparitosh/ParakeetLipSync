"""Smoke test: pure-logic checks + a CPU model forward.

Run (from repo root):  uv run python -m train.scripts.smoke_test
"""

from __future__ import annotations

import json

from train.inference.export_json import phonemes_to_visemes
from train.inference.timestamps import frames_to_timeline
from train.models.decoder import decode_ids, greedy_ctc_collapse
from train.preprocessing.vocab import encode, load_vocab
from train.training.metrics import phoneme_error_rate, realtime_factor

vocab = load_vocab()
s2i = {s: i for i, s in enumerate(vocab["symbols"])}
print(f"vocab: {vocab['num_classes']} classes, blank={vocab['blank_id']}, unk={vocab['unk_id']}")

# encode: stress strip + <unk> fallback
ids = encode(["HH", "AH0", "L", "OW1", "ZZZ"], vocab)
assert ids[:4] == [s2i["HH"], s2i["AH"], s2i["L"], s2i["OW"]]
assert ids[-1] == vocab["unk_id"]
print(f"encode ok: {ids}")

# CTC collapse: blank, HH HH, AH AH AH, L, OW OW  ->  HH AH L OW
seq = [0, s2i["HH"], s2i["HH"], s2i["AH"], s2i["AH"], s2i["AH"], s2i["L"], s2i["OW"], s2i["OW"]]
segs = greedy_ctc_collapse(seq)
assert decode_ids(seq) == [s2i["HH"], s2i["AH"], s2i["L"], s2i["OW"]]
print(f"collapse ok: {segs}")

timeline = frames_to_timeline(segs, vocab, refine=False)
assert timeline[0] == {"symbol": "HH", "start": 0.02, "end": 0.06}
print(f"timeline ok (raw spans): {timeline}")

# Refined timeline (default): boundaries at peak midpoints, full coverage.
refined = frames_to_timeline(segs, vocab, total_frames=9)
assert refined[0]["symbol"] == "HH" and refined[0]["start"] == 0.0
assert abs(refined[-1]["end"] - 0.18) < 1e-9          # covers the full 9 frames
from itertools import pairwise

assert all(b["start"] == a["end"] for a, b in pairwise(refined))  # contiguous
print(f"timeline ok (midpoint-refined): {refined}")

with open("train/vocab/viseme_map.json", encoding="utf-8") as f:
    viseme_map = json.load(f)
visemes = phonemes_to_visemes(timeline, viseme_map)
print(f"visemes ok: {visemes}")

assert phoneme_error_rate([decode_ids(seq)], [decode_ids(seq)], vocab) == 0.0
assert realtime_factor(10.0, 0.5) == 20.0
print("metrics ok")

# CPU model forward (downloads whisper-base on first run)
import torch

from train.models.whisper_ctc import WhisperCTC

model = WhisperCTC(num_classes=vocab["num_classes"])
out = model(torch.randn(2, 80, 3000))
assert tuple(out.shape) == (2, 1500, vocab["num_classes"]), out.shape
print(f"model forward ok: logits {tuple(out.shape)}, d_model={model.d_model}")

# Regression check: dropout must actually be applied. Setting config values
# after from_pretrained is a no-op because Whisper captures them at construction.
drop_model = WhisperCTC(
    num_classes=vocab["num_classes"], dropout=0.1, attention_dropout=0.1
)
assert drop_model.encoder.dropout == 0.1, drop_model.encoder.dropout
assert drop_model.encoder.layers[0].dropout == 0.1
assert drop_model.encoder.layers[0].self_attn.dropout == 0.1
print("regularisation ok: encoder/attention dropout = 0.1")

# 10 ms output via the learned 2x upsampler (1500 -> 3000 frames).
model10 = WhisperCTC(num_classes=vocab["num_classes"], output_hop_ms=10)
out10 = model10(torch.randn(1, 80, 3000))
assert tuple(out10.shape) == (1, 3000, vocab["num_classes"]), out10.shape
assert model10.frame_duration == 0.01
print(f"10 ms model forward ok: logits {tuple(out10.shape)}")
print("\nSMOKE TEST PASSED")
