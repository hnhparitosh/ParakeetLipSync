# scripts/

Helper scripts (dataset download, MFA alignment, eval runners). See `../PLAN.md`.

| Script | Purpose | Phase |
|---|---|---|
| `smoke_test.py` | Pure-logic + CPU forward sanity check | 1 |
| `smoke_test_phase2.py` | TextGrid parse, alignment, boundary error, beam fallback | 2 |
| `prepare_mfa_corpus.py` | LibriSpeech/VCTK tree → flat MFA corpus dir (wav + `.lab`) | 2 |
| `eval_boundaries.py` | PER + boundary error (ms) on an MFA-aligned set; greedy/beam | 2 |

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
