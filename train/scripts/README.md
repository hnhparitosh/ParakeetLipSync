# scripts/

Helper scripts (dataset download, MFA alignment, eval runners). See `../PLAN.md`.

| Script | Purpose | Phase |
|---|---|---|
| `smoke_test.py` | Pure-logic + CPU forward sanity check | 1 |
| `smoke_test_phase2.py` | TextGrid parse, alignment, boundary error, beam fallback | 2 |
| `prepare_mfa_corpus.py` | LibriSpeech/VCTK tree → flat MFA corpus dir (wav + `.lab`) | 2 |
| `export_common_voice.py` | CV17 parquet shards → filtered 16 kHz WAV + `.lab` | 3 |
| `bucket_common_voice.py` | CV client folders → client-disjoint train/dev MFA buckets | 3 |
| `split_aligned.py` | Saved aligned dataset → train/dev split (optionally speaker-disjoint) | 2 |
| `strip_aligned_spans.py` | Copy aligned dataset with frame labels removed (CTC-only) | 3 |
| `eval_boundaries.py` | PER + boundary error (ms) on an MFA-aligned set; greedy/beam | 2 |
| `compare_backends.py` | Custom vs Allosaurus vs Rhubarb: VSER, boundary error, RTF | 2 |

---

## Phase 2 — MFA boundary pipeline

speechocean762 (Phase 1) has **no timestamps**, so boundary supervision and the
boundary-error metric come from **Montreal Forced Aligner (MFA)** run over
permissive corpora: **LibriSpeech train-clean-100** and **VCTK** (both CC BY 4.0).
MFA itself is not a training dependency — it runs offline to produce TextGrids
that `prepare_aligned.py` ingests.

### 1. Install MFA (conda; WSL recommended on Windows)

MFA ships via conda-forge. espeak/MFA are far smoother under WSL/Linux than
native Windows.

```bash
conda create -n mfa -c conda-forge montreal-forced-aligner
conda activate mfa
mfa model download acoustic english_us_arpa
mfa model download dictionary english_us_arpa
```

### 2. Get the corpora

- LibriSpeech `train-clean-100`: https://www.openslr.org/12 (CC BY 4.0)
- VCTK 0.92: https://doi.org/10.7488/ds/2645 (CC BY 4.0)

Unpack under `train/data/` (gitignored).

### 3. Flatten to an MFA corpus dir

```bash
# from repo root, in the training env
uv run --project train python -m train.scripts.prepare_mfa_corpus \
    --dataset librispeech \
    --src train/data/LibriSpeech/train-clean-100 \
    --out train/data/librispeech_corpus

uv run --project train python -m train.scripts.prepare_mfa_corpus \
    --dataset vctk --src train/data/VCTK-Corpus-0.92 \
    --out train/data/vctk_corpus
```

(Use `--copy` if symlinks are unavailable.)

### 4. Align (in the `mfa` conda env)

```bash
mfa align train/data/librispeech_corpus english_us_arpa english_us_arpa \
    train/data/librispeech_aligned --clean -j 8
mfa align train/data/vctk_corpus english_us_arpa english_us_arpa \
    train/data/vctk_aligned --clean -j 8
```

### 5. Ingest TextGrids → aligned dataset (with boundaries)

```bash
uv run --project train python -m train.preprocessing.prepare_aligned \
    --wav-dir train/data/librispeech_corpus \
    --tg-dir  train/data/librispeech_aligned \
    --out     train/data/librispeech_aligned_ds

uv run --project train python -m train.preprocessing.prepare_aligned \
    --wav-dir train/data/vctk_corpus \
    --tg-dir  train/data/vctk_aligned \
    --out     train/data/vctk_aligned_ds
```

### 6. Train on the combined corpus

Point `data.aligned_dirs` in `configs/train_phase2.yaml` at the saved datasets
(hold one out for boundary eval), then:

```bash
uv run --project train python -m train.training.trainer \
    --config train/configs/train_phase2.yaml
```

### 7. Boundary + PER eval (native English)

```bash
uv run --project train python -m train.scripts.eval_boundaries \
    --checkpoint train/checkpoints/best.pt \
    --aligned-dir train/data/librispeech_aligned_ds \
    --max 500 --decode greedy
```

Reports PER and mean boundary error in ms — **MFA-agreement**, not human-gold
(no CC human-aligned phoneme-boundary corpus exists; see PLAN.md §0).

> **Status:** the Phase 2 run is complete (best PER 0.2301), but the aligned
> datasets are gitignored and absent from a fresh checkout. Steps 1–5 above must
> be re-run before evaluation could be reproduced; the boundary-error and RTF
> numbers themselves were not archived.

---

## Backend comparison

`compare_backends.py` runs the custom Whisper-CTC model, Allosaurus, and Rhubarb
on the same MFA-aligned utterances and reports:

- **VSER** — viseme sequence error rate (Levenshtein over Preston-Blair labels)
- **BE** — mean |predicted start − MFA start| in ms
- **RTF** — audio seconds / inference seconds (higher is faster)

```bash
uv run --project train python train/scripts/compare_backends.py \
    --aligned-dir train/data/librispeech_aligned_ds \
    --max 100
```

Rhubarb is auto-downloaded on Windows; on Linux/macOS install it manually and
put it on `PATH`, or pass `--skip rhubarb`. The comparison results have not been
archived yet.

---

## Phase 3 — Common Voice English subset

The local Phase 3 subset is six CV17 English train shards (~95 h after
filtering). The scripts are idempotent.

```bash
# 1. Fetch six shards (public; hf_transfer recommended)
HF_HUB_ENABLE_HF_TRANSFER=1 uv run --project train python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "fixie-ai/common_voice_17_0", repo_type="dataset",
    allow_patterns=[f"en/train-{i:05d}-of-00090.parquet" for i in range(6)],
    local_dir="train/data/common_voice_hf", max_workers=16,
)
PY

# 2. Filter/decode to 16 kHz WAV + lab (up_votes >= 2, down_votes == 0, 1-15 s)
uv run --project train python -m train.scripts.export_common_voice

# 3. Client-disjoint 2% dev + MFA speaker buckets
uv run --project train python -m train.scripts.bucket_common_voice

# 4. MFA align train/dev, then build aligned datasets
~/.local/bin/micromamba run -n mfa mfa align \
    train/data/cv_train_corpus english_us_arpa english_us_arpa \
    train/data/cv_train_aligned --clean -j 8
~/.local/bin/micromamba run -n mfa mfa align \
    train/data/cv_dev_corpus english_us_arpa english_us_arpa \
    train/data/cv_dev_aligned --clean -j 2

uv run --project train python -m train.preprocessing.prepare_aligned \
    --wav-dir train/data/cv_train_corpus --tg-dir train/data/cv_train_aligned \
    --out train/data/cv_aligned_train_ds
uv run --project train python -m train.preprocessing.prepare_aligned \
    --wav-dir train/data/cv_dev_corpus --tg-dir train/data/cv_dev_aligned \
    --out train/data/cv_aligned_dev_ds
```

# 5. CTC-only CV variant (selected Phase 3 recipe; no noisy MFA frame labels)
uv run --project train python -m train.scripts.strip_aligned_spans \
    --in train/data/cv_aligned_train_ds \
    --out train/data/cv_aligned_train_ctc_ds

# 6. Fine-tune (phase3c = best robustness variant)
uv run --project train python -m train.training.trainer \
    --config train/configs/train_phase3c.yaml
```

`train_phase3.yaml` (3 epochs, frame-CE on CV) and `train_phase3b.yaml`
(1 epoch, lower LR) are kept as the comparison runs; they improved native
boundaries but regressed CV/L2. The text→ARPABET bridge is
`train/preprocessing/phonemize.py` (`--download-nltk` once); MFA alignment uses
the word transcripts directly.

---

## Phase 2 recipe: aligned dev split + boundary-aware training

The Phase 2 config emits 10 ms frames and optimises frame-level CE from MFA
boundaries (primary) plus CTC (auxiliary). To log boundary metrics during
training, hold out an aligned dev set. For LibriSpeech, `--by-speaker` keeps
whole speakers out of training:

```bash
uv run --project train python -m train.scripts.split_aligned \
    --in train/data/librispeech_aligned_ds \
    --train-out train/data/librispeech_aligned_train_ds \
    --dev-out train/data/librispeech_aligned_dev_ds \
    --dev-utts 500 --by-speaker
```

Then in `configs/train_phase2.yaml`:

```yaml
data:
  aligned_dirs:
    - train/data/librispeech_aligned_train_ds
  aligned_dev_dirs:
    - train/data/librispeech_aligned_dev_ds
training:
  init_from: train/checkpoints/phase1/best.pt
```

```bash
uv run --project train python -m train.training.trainer \
    --config train/configs/train_phase2.yaml
```

Each epoch logs dev/test PER (S/D/I), median refined phone duration, posterior
entropy, and — when `aligned_dev_dirs` is set — boundary P/R/F1@20 ms and mean
boundary error for both the raw argmax and peak-midpoint rules. All boundary
numbers are MFA agreement, not human gold.

`eval_boundaries.py` reads the frame rate from the checkpoint (20 ms legacy,
10 ms new), so it works with either:

```bash
uv run --project train python -m train.scripts.eval_boundaries \
    --checkpoint train/checkpoints/phase2/best.pt \
    --aligned-dir train/data/librispeech_aligned_dev_ds \
    --max 500 --decode greedy

# optional KenLM phone n-gram (requires the kenlm bindings + a .arpa/.bin model)
uv run --project train python -m train.scripts.eval_boundaries \
    --checkpoint train/checkpoints/phase2/best.pt \
    --aligned-dir train/data/librispeech_aligned_dev_ds \
    --max 500 --decode beam --kenlm path/to/phone.arpa
```
