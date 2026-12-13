"""Smoke test: boundary refinement + evaluation metrics (pure logic, no GPU/data).

Covers:
  * refine_segments   - peak-midpoint boundary reconstruction
  * boundary_prf      - SuperSeg-style sequential boundary matching
  * posterior_stats   - calibration diagnostics
  * per_breakdown     - S/D/I split consistent with PER
  * CTCCollator guards - 30 s / feasibility drops (needs `datasets`+`transformers`
    only for the feature extractor; skipped if unavailable)

Run (from repo root):  uv run --project train python -m train.scripts.smoke_test_refine
"""

from __future__ import annotations

import tempfile
from pathlib import Path

# --- 1. refine_segments ------------------------------------------------------
from train.models.decoder import greedy_ctc_collapse, refine_segments

# Two 1-frame spikes then a 3-frame segment: raw spans are 20/20/60 ms.
seq = [0, 5, 0, 0, 7, 0, 0, 0, 3, 3, 3, 0]
segs = greedy_ctc_collapse(seq)
assert [(t, e - s) for t, s, e in segs] == [(5, 1), (7, 1), (3, 3)], segs

refined = refine_segments(segs, total_frames=len(seq))
# Peak centres at frames 1, 4, 9 -> midpoints 2.5 and 6.5 (int rounding is
# deterministic and both sides use the same value, so spans stay contiguous).
assert [(t, s, e) for t, s, e in refined] == [(5, 0, 2), (7, 2, 6), (3, 6, 12)], refined
assert refined[0][1] == 0 and refined[-1][2] == len(seq)  # covers the whole clip
from itertools import pairwise

assert all(a[2] == b[1] for a, b in pairwise(refined))  # contiguous
print(f"refine_segments ok: raw {[ (e-s) for _,s,e in segs]} -> "
      f"{[(e-s) for _,s,e in refined]} frames")

# Single segment: covers everything.
one = refine_segments([(5, 2, 3)], 10)
assert one == [(5, 0, 10)], one
assert refine_segments([], 10) == []
print("refine_segments edge cases ok")

# --- 2. boundary_prf (sequential matching) -----------------------------------

from train.training.metrics import boundary_prf

ref = [0.00, 0.50, 1.00, 1.50]
# Perfect: every ref hit exactly once (strictly inside the 20 ms tolerance —
# exact-boundary values would trip float error, e.g. |1.02-1.00| > 0.02).
p = boundary_prf(ref, [0.005, 0.495, 1.01, 1.495], 0.02)
assert (p["precision"], p["recall"], p["f1"]) == (1.0, 1.0, 1.0), p
# Cluster of duplicates around one true boundary: ONE hit, extras count as
# false positives (the naive R-value failure mode this guards against).
p = boundary_prf([0.50], [0.49, 0.50, 0.51, 0.52], 0.02)
assert p["hits"] == 1 and abs(p["precision"] - 0.25) < 1e-9 and p["recall"] == 1.0, p
# Missing + extra boundaries.
p = boundary_prf([0.0, 0.5, 1.0], [0.5], 0.02)
assert p["recall"] == 1 / 3 and p["precision"] == 1.0, p
# No hypotheses / no references.
assert boundary_prf([], [], 0.02)["f1"] == 0.0
print("boundary_prf ok (incl. duplicate-cluster penalty)")

# --- 3. posterior_stats ------------------------------------------------------

import numpy as np

from train.training.metrics import posterior_stats

uniform = np.zeros((50, 41), dtype="float32")
stats = posterior_stats(uniform)
assert abs(stats["mean_max_posterior"] - 1 / 41) < 1e-6
assert abs(stats["mean_entropy_nats"] - np.log(41)) < 1e-4  # max entropy
peaky = np.full((50, 41), -20.0, dtype="float32")
peaky[:, 3] = 20.0
stats = posterior_stats(peaky)
assert stats["mean_max_posterior"] > 0.999 and stats["mean_entropy_nats"] < 0.01
print(f"posterior_stats ok: uniform entropy {np.log(41):.2f}, peaky "
      f"{posterior_stats(peaky)['mean_entropy_nats']:.4f} nats")

# --- 4. per_breakdown vs phoneme_error_rate ----------------------------------

from train.preprocessing.vocab import load_vocab
from train.training.metrics import per_breakdown, phoneme_error_rate

vocab = load_vocab()
sym = {s: i for i, s in enumerate(vocab["symbols"])}
ref = [[sym["HH"], sym["AH"], sym["L"], sym["OW"]]]
hyp = [[sym["HH"], sym["EY"], sym["OW"]]]  # sub + del
per = phoneme_error_rate(ref, hyp, vocab)
bd = per_breakdown(ref, hyp, vocab)
assert abs(bd["per"] - per) < 1e-12, (bd, per)
assert abs(bd["sub"] - 0.25) < 1e-12 and abs(bd["del"] - 0.25) < 1e-12 and bd["ins"] == 0.0
print(f"per_breakdown ok: PER {per:.3f} = sub {bd['sub']:.3f} + del {bd['del']:.3f} "
      f"+ ins {bd['ins']:.3f}")

# --- 4b. speaker-disjoint dev split ------------------------------------------
from train.training.datamodule import speaker_disjoint_indices

speakers = ["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10
dev_idx, train_idx = speaker_disjoint_indices(speakers, dev_utts=15, seed=0)
dev_spk = {speakers[i] for i in dev_idx}
train_spk = {speakers[i] for i in train_idx}
assert len(dev_idx) >= 15 and dev_spk.isdisjoint(train_spk), (dev_spk, train_spk)
assert set(dev_idx).isdisjoint(train_idx)
print(f"speaker-disjoint split ok: dev={sorted(dev_spk)}, train={sorted(train_spk)}")

# --- 4c. calibration must exclude padding frames -----------------------------
import torch

from train.training.trainer import _real_frame_logits

logits = torch.full((2, 20, 5), -10.0)
lengths = [5, 5]
real = _real_frame_logits(logits, lengths)
assert real.shape == (10, 5), real.shape
print("real-frame calibration slice ok: [2, 20, V] -> [10, V]")

# --- 5. CTCCollator guards + frame targets (needs transformers + datasets) ---

try:
    import io

    import numpy as np
    import soundfile as sf
    from transformers import WhisperFeatureExtractor

    from train.training.datamodule import CTCCollator

    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-base")

    def _utt(seconds: float, n_phones: int, spans: list[list[float]] | None = None) -> dict:
        wav = np.zeros(int(seconds * 16000), dtype="float32")
        buf = io.BytesIO()
        sf.write(buf, wav, 16000, format="WAV")
        buf.seek(0)
        return {
            "audio": {"bytes": buf.read(), "path": None},
            "phone_ids": [sym["AH"]] * n_phones,
            "phones": ["AH"] * n_phones,
            "phone_spans": spans or [],
            "utt_id": f"utt_{seconds}s_{n_phones}",
        }

    coll = CTCCollator(fe)
    ok = _utt(2.0, 10)
    too_long = _utt(35.0, 10)          # > 30 s window: labels would outlive audio
    infeasible = _utt(1.0, 200)        # 2*200-1 > 50 frames: CTC infeasible
    batch = coll([ok, too_long, infeasible])
    assert batch["input_lengths"].tolist() == [100], batch["input_lengths"]
    assert batch["target_lengths"].tolist() == [10]
    assert coll._warned, "guards should have recorded drops"
    print(f"collator guards ok: dropped {coll._warned}")

    # Frame-level CE targets from MFA spans: 2 s -> 100 frames @ 20 ms,
    # four contiguous 0.5 s phones -> 25 frames each.
    spans = [[0.0, 0.5], [0.5, 1.0], [1.0, 1.5], [1.5, 2.0]]
    framed = coll([_utt(2.0, 4, spans=spans)])
    ft = framed["frame_targets"][0]
    assert ft.shape[0] == 1500, ft.shape
    assert (ft[:25] == sym["AH"]).all() and (ft[25:50] == sym["AH"]).all()
    assert (ft[100:] == -100).all(), "padding must use ignore_index"
    print("frame targets ok: 20 ms spans -> 25-frame phones, padding ignored")

    coll10 = CTCCollator(fe, output_hop_ms=10)
    framed10 = coll10([_utt(2.0, 4, spans=spans)])
    assert framed10["input_lengths"].tolist() == [200]
    ft10 = framed10["frame_targets"][0]
    assert ft10.shape[0] == 3000
    assert (ft10[:50] == sym["AH"]).all() and (ft10[200:] == -100).all()
    print("frame targets ok: 10 ms path -> 200 frames, 50-frame phones")

    # Aligned datasets carry a separate absolute audio_path because the HF
    # Audio cast strips directories. The collator must prefer it.
    with tempfile.TemporaryDirectory() as d:
        wav_path = Path(d) / "aligned.wav"
        sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000)
        path_ex = {
            "audio": {"bytes": None, "path": "aligned.wav"},
            "audio_path": str(wav_path),
            "phone_ids": [sym["AH"]],
            "phones": ["AH"],
            "phone_spans": [[0.0, 1.0]],
            "utt_id": "aligned",
        }
        path_batch = coll([path_ex])
        assert path_batch["input_lengths"].tolist() == [50], path_batch["input_lengths"]
        print("audio_path fallback ok: aligned file decoded despite basename-only audio")
except ImportError:
    print("collator guard check skipped (transformers/datasets not installed)")

print("\nREFINE SMOKE TEST PASSED")
