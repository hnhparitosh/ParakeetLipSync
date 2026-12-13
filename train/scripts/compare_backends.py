"""Objective comparison: Custom Whisper-CTC vs Allosaurus vs Rhubarb Lip Sync.

Ground truth: MFA-aligned LibriSpeech phoneme boundaries converted to the
Preston-Blair viseme set via viseme_map.json. All three backends produce
Preston-Blair viseme timelines, so comparison is apples-to-apples at the
viseme level.

Metrics (per backend, averaged over utterances):
  VSER  — Viseme Sequence Error Rate  (Levenshtein / |ref|, like WER but visemes)
  BE    — Mean boundary error (ms)    predicted start vs MFA start, over aligned pairs
  RTF   — Realtime factor             audio_seconds / infer_seconds  (higher = faster)

Rhubarb:
  Auto-downloads the Windows binary to train/tools/rhubarb.exe on first run if
  not already on PATH. Requires internet on first run (~30 MB).
  Rhubarb mouth-shape letters are mapped to Preston-Blair names for comparison:
    A->MBP  B->rest  C->E  D->AI  E->O  F->WQ  G->FV  H->L  X->rest

Run (from repo root):
  uv run --project train python train/scripts/compare_backends.py \
      --aligned-dir train/data/librispeech_aligned_ds --max 100

  # skip a backend:
  uv run --extra model python train/scripts/compare_backends.py \
      --aligned-dir train/data/librispeech_aligned_ds --max 100 \
      --skip rhubarb
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

# Make train.* importable from repo root regardless of how the script is invoked,
# and parakeet_lipsync (src layout) importable without installing the app.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from datasets import load_from_disk

from parakeet_lipsync.mouth_shapes import (
    DEFAULT_MIN_SHAPE_DURATION,
    build_shape_timeline,
    ipa_to_shape,
)
from train.inference.infer import CTCInference
from train.models.decoder import greedy_ctc_collapse, refine_segments
from train.preprocessing.vocab import load_vocab

SAMPLE_RATE = 16000


def _as_wav(path: str) -> tuple[str, bool]:
    """Return (wav_path, needs_cleanup). Converts non-WAV to a temp WAV if needed."""
    if path.lower().endswith(".wav"):
        return path, False
    import librosa
    import soundfile as sf
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)  # noqa: SIM115 - unlinked by caller
    sf.write(tmp.name, audio, SAMPLE_RATE)
    return tmp.name, True

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = _REPO_ROOT / "train" / "tools"
_DEFAULT_CKPT = _REPO_ROOT / "train" / "checkpoints" / "best.pt"
_DEFAULT_VOCAB = _REPO_ROOT / "train" / "vocab" / "phoneme_vocab.json"
_DEFAULT_VISEME = _REPO_ROOT / "train" / "vocab" / "viseme_map.json"

# Rhubarb mouth-shape letter → Preston-Blair name.
# Rhubarb A–H are the extended Preston-Blair set; X is idle/rest.
RHUBARB_TO_PB: dict[str, str] = {
    "A": "MBP",   # lips pressed (P/B/M)
    "B": "etc",   # default open for nasals/dentals (N, Z...) — papagayo-ng maps to etc, not rest
    "C": "E",     # open, D/S/T/N
    "D": "AI",    # wide open, A/I
    "E": "O",     # oval, O
    "F": "WQ",    # rounded, W/OO
    "G": "FV",    # lower lip under upper teeth, F/V
    "H": "L",     # tongue-tip shapes, L/TH
    "X": "rest",  # idle
}

# Rhubarb Windows download (GitHub releases).
_RHUBARB_WIN_URL = (
    "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/"
    "v1.13.0/Rhubarb-Lip-Sync-1.13.0-Windows.zip"
)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class VisemeSpan:
    viseme: str
    start: float   # seconds
    end: float     # seconds


@dataclass
class BackendResult:
    name: str
    spans: list[VisemeSpan] = field(default_factory=list)
    infer_time: float = 0.0   # wall-clock seconds
    error: str = ""           # non-empty if backend failed for this utt


# ---------------------------------------------------------------------------
# Metrics (no external dependencies)
# ---------------------------------------------------------------------------

def _levenshtein(a: Sequence, b: Sequence) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            temp = dp[j]
            dp[j] = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = temp
    return dp[m]


def viseme_sequence_error_rate(ref: list[VisemeSpan], hyp: list[VisemeSpan]) -> float:
    """Levenshtein over viseme label sequences / len(ref)."""
    if not ref:
        return 0.0
    return _levenshtein([s.viseme for s in ref], [s.viseme for s in hyp]) / len(ref)


def _align_boundary_errors(
    ref: list[VisemeSpan], hyp: list[VisemeSpan]
) -> list[float]:
    """|hyp_start - ref_start| (s) for aligned pairs (Levenshtein traceback)."""
    a = [s.viseme for s in ref]
    b = [s.viseme for s in hyp]
    n, m = len(a), len(b)
    # build cost table
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i-1][j-1] + (a[i-1] != b[j-1]),
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
            )
    # traceback
    errors: list[float] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (a[i-1] != b[j-1]):
            if a[i-1] == b[j-1]:  # equal — measure boundary
                errors.append(abs(hyp[j-1].start - ref[i-1].start))
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            i -= 1
        else:
            j -= 1
    return errors


def mean_boundary_error_ms(ref: list[VisemeSpan], hyp: list[VisemeSpan]) -> float:
    errs = _align_boundary_errors(ref, hyp)
    return 1000.0 * sum(errs) / len(errs) if errs else float("nan")


# ---------------------------------------------------------------------------
# Ground truth from MFA-aligned dataset
# ---------------------------------------------------------------------------

def mfa_ground_truth(example: dict, viseme_map: dict) -> list[VisemeSpan]:
    """MFA phones + spans -> Preston-Blair viseme timeline.

    Built with the SAME smoothing rules as every backend (merge, minimum
    duration, gap fill) so VSER measures mouth-shape agreement rather than
    differences in post-processing.
    """
    phones: list[str] = example["phones"]
    spans: list[list[float]] = example["phone_spans"]
    total = spans[-1][1] if spans else 0.0
    raw = [(viseme_map.get(ph, "rest"), s, e) for ph, (s, e) in zip(phones, spans)]
    return [VisemeSpan(v, s, e) for v, s, e in build_shape_timeline(
        raw, total, DEFAULT_MIN_SHAPE_DURATION
    )]


def audio_path(example: dict) -> str:
    p = example.get("audio_path") or (example.get("audio") or {}).get("path", "")
    if not p:
        raise ValueError("No audio path in dataset row; rebuild with prepare_aligned.py")
    return p


# ---------------------------------------------------------------------------
# Backend: Custom Whisper-CTC
# ---------------------------------------------------------------------------

def run_custom(engine: CTCInference, vocab: dict, viseme_map: dict,
               wav: str) -> BackendResult:
    """Whisper-CTC with the same timeline rules the app uses:
    peak-midpoint boundaries + shared smoothing."""
    symbols = vocab["symbols"]
    blank_id = vocab["blank_id"]
    t0 = time.perf_counter()
    try:
        logits, _ = engine.logits(wav)
        frame_duration = engine.frame_duration
        n_frames = max(1, logits.shape[0])
        segments = greedy_ctc_collapse(logits.argmax(-1).tolist(), blank_id)
        refined = refine_segments(segments, n_frames)
        raw = [
            (viseme_map.get(symbols[tok], "rest"), s * frame_duration, e * frame_duration)
            for tok, s, e in refined
        ]
        spans = [VisemeSpan(v, s, e) for v, s, e in
                 build_shape_timeline(raw, n_frames * frame_duration, DEFAULT_MIN_SHAPE_DURATION)]
        return BackendResult("custom", spans, time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 - harness collects backend failures
        return BackendResult("custom", error=str(e), infer_time=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Backend: Allosaurus
# ---------------------------------------------------------------------------

_IPA_PB_PATH = _REPO_ROOT / "ipa_preston_blair.json"

def _load_ipa_pb() -> dict[str, str]:
    with open(_IPA_PB_PATH, encoding="utf-8") as f:
        return json.load(f)


def run_allosaurus(model, ipa_pb: dict, wav: str) -> BackendResult:
    """Allosaurus with the shared IPA fallback + smoothing.

    ipa_to_shape strips the diacritics Allosaurus adds (lʲ, s̪, tʰ, ...) before
    giving up — without it, ~30 % of phones on real speech were unknown symbols
    silently mapped to 'rest' (closed mouth), corrupting both the animation and
    this comparison.
    """
    t0 = time.perf_counter()
    wav, cleanup = _as_wav(wav)
    try:
        raw = model.recognize(wav, timestamp=True)
        raw_spans: list[tuple[str, float, float]] = []
        for line in raw.strip().split("\n"):
            parts = line.split()
            if len(parts) < 3:
                continue
            start, dur = float(parts[0]), float(parts[1])
            raw_spans.append((ipa_to_shape(parts[2], ipa_pb), start, start + dur))
        total = raw_spans[-1][2] if raw_spans else 0.0
        spans = [VisemeSpan(v, s, e) for v, s, e in
                 build_shape_timeline(raw_spans, total, DEFAULT_MIN_SHAPE_DURATION)]
        return BackendResult("allosaurus", spans, time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 - harness collects backend failures
        return BackendResult("allosaurus", error=str(e), infer_time=time.perf_counter() - t0)
    finally:
        if cleanup:
            os.unlink(wav)


# ---------------------------------------------------------------------------
# Backend: Rhubarb
# ---------------------------------------------------------------------------

def _find_or_download_rhubarb() -> str | None:
    """Return path to rhubarb executable, downloading if needed. None if unavailable."""
    # Already on PATH?
    found = shutil.which("rhubarb")
    if found:
        return found
    # Cached in train/tools/? (look for exe next to its res/ dir)
    exe_name = "rhubarb.exe" if platform.system() == "Windows" else "rhubarb"
    # Check for a versioned subdirectory first (how the zip extracts).
    for candidate in sorted(_TOOLS_DIR.rglob(exe_name), key=lambda p: len(p.parts)):
        if (candidate.parent / "res").is_dir():
            return str(candidate)
    # Download (Windows only for now; Linux/Mac: tell user to install manually)
    if platform.system() != "Windows":
        print(
            "  [rhubarb] Not found on PATH. On Linux/Mac install manually from "
            "https://github.com/DanielSWolf/rhubarb-lip-sync/releases and put it on PATH."
        )
        return None
    print(f"  [rhubarb] Downloading to {_TOOLS_DIR} (~30 MB)...")
    _TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = _TOOLS_DIR / "rhubarb.zip"
    try:
        urllib.request.urlretrieve(_RHUBARB_WIN_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(_TOOLS_DIR)
        zip_path.unlink()
        # Find the exe next to its res/ dir.
        for candidate in sorted(_TOOLS_DIR.rglob(exe_name), key=lambda p: len(p.parts)):
            if (candidate.parent / "res").is_dir():
                print(f"  [rhubarb] Ready -> {candidate}")
                return str(candidate)
        print("  [rhubarb] exe not found after extraction.")
        return None
    except Exception as e:  # noqa: BLE001 - harness collects backend failures
        print(f"  [rhubarb] Download failed: {e}")
        return None


def run_rhubarb(rhubarb_exe: str, wav: str) -> BackendResult:
    t0 = time.perf_counter()
    wav, cleanup = _as_wav(wav)
    try:
        with tempfile.TemporaryDirectory() as d:
            out_json = Path(d) / "out.json"
            result = subprocess.run(  # noqa: PLW1510 - returncode checked below
                [rhubarb_exe, wav, "-f", "json", "-o", str(out_json),
                 "--machineReadable", "--quiet"],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode != 0:
                return BackendResult(
                    "rhubarb",
                    error=f"exit {result.returncode}: {result.stderr[:200]}",
                    infer_time=time.perf_counter() - t0,
                )
            data = json.loads(out_json.read_text(encoding="utf-8"))
        cues = data.get("mouthCues", [])
        raw = [(RHUBARB_TO_PB.get(c["value"], "rest"), float(c["start"]), float(c["end"]))
               for c in cues]
        total = raw[-1][2] if raw else 0.0
        spans = [VisemeSpan(v, s, e) for v, s, e in
                 build_shape_timeline(raw, total, DEFAULT_MIN_SHAPE_DURATION)]
        return BackendResult("rhubarb", spans, time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 - harness collects backend failures
        return BackendResult("rhubarb", error=str(e), infer_time=time.perf_counter() - t0)
    finally:
        if cleanup:
            os.unlink(wav)


# ---------------------------------------------------------------------------
# Aggregation + reporting
# ---------------------------------------------------------------------------

@dataclass
class Accumulator:
    vser_sum: float = 0.0
    be_sum: float = 0.0
    be_n: int = 0
    rtf_audio: float = 0.0
    rtf_infer: float = 0.0
    churn_sum: float = 0.0   # mouth-shape changes per second, summed per utt
    errors: int = 0
    utts: int = 0


def _update(acc: Accumulator, ref: list[VisemeSpan], res: BackendResult,
            audio_dur: float) -> None:
    acc.utts += 1
    if res.error:
        acc.errors += 1
        return
    acc.vser_sum += viseme_sequence_error_rate(ref, res.spans)
    errs = _align_boundary_errors(ref, res.spans)
    if errs:
        acc.be_sum += sum(errs)
        acc.be_n += len(errs)
    acc.rtf_audio += audio_dur
    acc.rtf_infer += res.infer_time
    if audio_dur > 0:
        changes = 1 + sum(1 for i in range(1, len(res.spans))
                          if res.spans[i].viseme != res.spans[i - 1].viseme)
        acc.churn_sum += changes / audio_dur


def _report(accs: dict[str, Accumulator]) -> None:
    print()
    header = f"{'Backend':<14} {'VSER':>8} {'Boundary (ms)':>15} {'Churn/s':>8} {'RTF':>8} {'Errors':>8}"
    print(header)
    print("-" * len(header))
    for name, acc in accs.items():
        n = acc.utts - acc.errors
        vser  = f"{acc.vser_sum / n:.4f}" if n else "—"
        be    = f"{1000 * acc.be_sum / acc.be_n:.1f}" if acc.be_n else "—"
        churn = f"{acc.churn_sum / n:.1f}" if n else "—"
        rtf   = f"{acc.rtf_audio / acc.rtf_infer:.1f}x" if acc.rtf_infer > 0 else "—"
        errs  = f"{acc.errors}/{acc.utts}"
        print(f"{name:<14} {vser:>8} {be:>15} {churn:>8} {rtf:>8} {errs:>8}")
    print()
    print("VSER  = Viseme Sequence Error Rate (lower is better)")
    print("BE    = mean |predicted_start - MFA_start| in ms (lower is better)")
    print("Churn = mouth-shape changes per second (natural speech 2-4; flicker >5)")
    print("RTF   = audio_duration / infer_time (higher is faster)")
    print("ALL backends (and the reference) share one smoothing rule set")
    print("(merge + 70 ms floor + gap fill) — see parakeet_lipsync/mouth_shapes.py.")
    print("BE is MFA-agreement (pseudo-gold), not human-annotated ground truth.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Custom / Allosaurus / Rhubarb on MFA-aligned data."
    )
    parser.add_argument("--aligned-dir", required=True,
                        help="path to librispeech_aligned_ds (from prepare_aligned.py)")
    parser.add_argument("--max", type=int, default=100,
                        help="max utterances to evaluate (default 100)")
    parser.add_argument("--checkpoint", default=str(_DEFAULT_CKPT))
    parser.add_argument("--vocab", default=str(_DEFAULT_VOCAB))
    parser.add_argument("--viseme-map", default=str(_DEFAULT_VISEME))
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["custom", "allosaurus", "rhubarb"],
                        help="backends to skip")
    args = parser.parse_args()

    # --- load shared resources ---
    vocab = load_vocab(args.vocab)
    with open(args.viseme_map, encoding="utf-8") as f:
        viseme_map: dict[str, str] = json.load(f)

    ds = load_from_disk(args.aligned_dir)
    if args.max and args.max < len(ds):
        ds = ds.select(range(args.max))
    print(f"Evaluating {len(ds)} utterances from {args.aligned_dir}")

    # --- initialise backends ---
    backends: list[str] = []

    custom_engine = None
    if "custom" not in args.skip:
        ckpt = Path(args.checkpoint)
        if not ckpt.exists():
            print(f"  [custom] Checkpoint not found at {ckpt} — skipping.")
        else:
            print(f"  [custom] Loading checkpoint {ckpt}...")
            custom_engine = CTCInference(str(ckpt))
            backends.append("custom")

    allo_model = None
    if "allosaurus" not in args.skip:
        try:
            from allosaurus.app import read_recognizer
            print("  [allosaurus] Loading model...")
            allo_model = read_recognizer()
            ipa_pb = _load_ipa_pb()
            backends.append("allosaurus")
        except Exception as e:  # noqa: BLE001 - harness collects backend failures
            print(f"  [allosaurus] Failed to load: {e} — skipping.")

    rhubarb_exe = None
    if "rhubarb" not in args.skip:
        rhubarb_exe = _find_or_download_rhubarb()
        if rhubarb_exe:
            backends.append("rhubarb")
        else:
            print("  [rhubarb] Not available — skipping.")

    if not backends:
        print("No backends available — nothing to compare.")
        return

    print(f"\nRunning backends: {', '.join(backends)}\n")

    accs: dict[str, Accumulator] = {b: Accumulator() for b in backends}

    # Pre-compute ground truth and audio paths once (shared across backend loops).
    rows: list[tuple[list[VisemeSpan], str, float]] = []
    for ex in ds:
        ref = mfa_ground_truth(ex, viseme_map)
        if not ref:
            continue
        wav = audio_path(ex)
        audio_dur = ex["phone_spans"][-1][1] if ex.get("phone_spans") else 0.0
        rows.append((ref, wav, audio_dur))

    def _run_loop(name: str, fn: Callable[[str], BackendResult]) -> Accumulator:
        acc = Accumulator()
        for i, (ref, wav, audio_dur) in enumerate(rows):
            if i % 10 == 0:
                print(f"  [{name}] {i+1}/{len(rows)}  {Path(wav).name}")
            try:
                res = fn(wav)
            except Exception as e:  # noqa: BLE001 - harness collects backend failures
                res = BackendResult(name, error=str(e))
            _update(acc, ref, res, audio_dur)
        print(f"  [{name}] done")
        return acc

    runners: dict[str, Callable[[str], BackendResult]] = {}
    if custom_engine and "custom" in accs:
        runners["custom"] = lambda w: run_custom(custom_engine, vocab, viseme_map, w)
    if allo_model and "allosaurus" in accs:
        runners["allosaurus"] = lambda w: run_allosaurus(allo_model, ipa_pb, w)
    if rhubarb_exe and "rhubarb" in accs:
        runners["rhubarb"] = lambda w: run_rhubarb(rhubarb_exe, w)

    print(f"\nRunning {len(runners)} backend loops in parallel...\n")
    with ThreadPoolExecutor(max_workers=len(runners)) as pool:
        futures = {pool.submit(_run_loop, name, fn): name for name, fn in runners.items()}
        for fut in as_completed(futures):
            name = futures[fut]
            accs[name] = fut.result()

    _report(accs)


if __name__ == "__main__":
    main()
