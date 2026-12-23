# Training

Whisper-encoder + CTC phoneme model for Parakeet Lip Sync. The trained model
is exported to ONNX and used by the app through ONNX Runtime.

The custom model is a small English phoneme recognizer trained for animation
lip sync and performs better than the general-purpose Allosaurus model on our
100-clip benchmark (PER 0.105 vs 0.201; fewer substitutions/insertions, no empty
detections). Allosaurus targets 2000+ languages; this model is compact and
specialized for the app's 39-phone animation vocabulary.

## Setup

```bash
uv sync --project train
```

Training data and checkpoints are gitignored under `train/data/` and
`train/checkpoints/`. To retrain, fetch the permissively licensed corpora
used here (speechocean762, LibriSpeech train-clean-100, Common Voice 17 EN),
prepare them under `train/data/`, and run the alignment scripts in
`train/preprocessing/` and `train/scripts/` as needed. MFA alignment is
performed offline with `english_us_arpa`.

## Train

```bash
uv run --project train python -m train.training.trainer \
    --config train/configs/train.yaml

# Example: boundary-aware 10 ms recipe, warm-started from phase 1
uv run --project train python -m train.training.trainer \
    --config train/configs/train_phase2.yaml
```

Configs: `train.yaml` (bootstrap), `train_phase2.yaml` (10 ms + frame CE),
`train_phase2_l2.yaml` (L2-balanced), `train_phase3.yaml` /
`train_phase3b.yaml` / `train_phase3c.yaml` (Common Voice fine-tune variants).

## Export ONNX

Export the trained checkpoint after or alongside training:

```bash
# Standalone
uv run --project train python -m train.exports.export_onnx \
    --checkpoint train/checkpoints/phase2_l2/best.pt \
    --output train/checkpoints/phase2_l2/model.onnx \
    --model-id parakeet-lipsync-whisper-base-ctc-en-10ms

# Or from the trainer after training
uv run --project train python -m train.training.trainer \
    --config train/configs/train_phase2_l2.yaml \
    --export-onnx train/checkpoints/phase2_l2/model.onnx
```

The ONNX model takes `input_features` `[batch, 80, 3000]` (16 kHz log-mel,
30 s window) and returns `logits` `[batch, T, 41]` (1500 frames at 20 ms,
3000 at 10 ms). Export validates PyTorch/ONNX Runtime parity automatically.

## Evaluate

```bash
uv run --project train python -m train.scripts.eval_boundaries \
    --checkpoint train/checkpoints/phase2_l2/best.pt \
    --aligned-dir train/data/librispeech_aligned_dev_ds --max 500

uv run --project train python -m train.scripts.compare_backends \
    --aligned-dir train/data/librispeech_aligned_dev_ds --max 100
```

## Data, Model, and License Attribution

Project code is MIT-licensed. The trained model is initialized from
`openai/whisper-base` (OpenAI Whisper: MIT; Hugging Face model card metadata:
Apache-2.0; cite Radford et al., 2022) and trained on:

- **speechocean762** — open-source non-native English corpus, free for
  commercial and non-commercial use; Hugging Face dataset card lists
  Apache-2.0. Cite Zhang et al., *speechocean762: An Open-Source Non-native
  English Speech Corpus For Pronunciation Assessment*, Interspeech 2021.
- **LibriSpeech train-clean-100** — CC BY 4.0 (OpenSLR SLR12,
  https://www.openslr.org/12/). Cite Panayotov et al., *LibriSpeech: An ASR
  Corpus Based on Public Domain Audio Books*, ICASSP 2015. Audio was resampled
  and MFA-aligned for training.
- **Common Voice 17 English** — CC0 1.0 (Mozilla Common Voice; via the
  `fixie-ai/common_voice_17_0` Hugging Face mirror). Cite Mozilla Common Voice
  17.0. CC0 requires no attribution; respect Mozilla's terms (no speaker
  identification or dataset re-hosting).
- **Montreal Forced Aligner (MFA)** — software MIT; `english_us_arpa`
  acoustic and dictionary models CC BY 4.0. Cite McAuliffe & Sonderegger,
  *Montreal Forced Aligner: Trainable Text-Speech Alignment Using Kaldi*,
  Interspeech 2017, and the MFA model documentation. Alignments are
  pseudo-gold, not human-annotated ground truth.
- **G2P helpers** — `g2p-en` (Apache-2.0) and CMUdict (BSD-2-Clause), used
  for Common Voice transcript phonemization.

For the Hugging Face model release, keep these attributions and the MIT /
Apache-2.0 / CC BY 4.0 notices in the model card and repository.
