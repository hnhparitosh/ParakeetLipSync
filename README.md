# Parakeet Lip Sync

Parakeet Lip Sync is an open-source automatic lip-syncing tool for 2D animation. It analyzes audio recordings and generates mouth shape timings that can be exported for use in animation software.

## About

Inspired by tools like [Papagayo](https://www.lostmarble.com/papagayo/), [Yolo](https://yolo.sourceforge.net/), and [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync), Parakeet aims to provide a modern, deep learning-powered alternative that is fully open-source.

This project is under development. Don't be surprised if it crashes 🐛, burns 🔥, eats your lunch 🍔, or fails to behave as it's supposed to 😱.

## Features

- **Two phoneme-recognition backends** - Allosaurus (pretrained) or the project's own Whisper-CTC model
- **Automatic phoneme recognition** - Uses deep learning to detect speech sounds
- **Real-time waveform visualization** - View and navigate audio with zoom/scroll
- **Live mouth shape preview** - See the current mouth shape during playback
- **Mouth shape / phoneme sets** - Preston Blair, Rhubarb (A–H + X), Fleming & Dobbs, and CMU-39
- **Export formats**:
  - Parakeet text
  - Rhubarb TSV / XML / JSON / DAT (A–H/X, optional Preston names)
  - Papagayo Moho DAT, ALELO timing, voice JSON, image sequence
  - Papagayo project files (`.pgo`, `.pg2`)
- **Keyboard shortcuts** for efficient workflow
- **Cross-platform** - Built with DearPyGui

## Installation

### Using uv (recommended)

```bash
# Install uv if you haven't already
# https://docs.astral.sh/uv/getting-started/installation/

# Clone the repository
git clone https://github.com/hnhparitosh/ParakeetLipSync.git
cd parakeet_lipsync

# Run the application
uv run parakeet
```

### Development Setup

```bash
# Sync dependencies
uv sync

# Run in development mode
uv run python -m parakeet_lipsync.main
```

## Usage

1. **Open an audio file** (`Ctrl+O`) - Supports WAV and MP3 formats
2. **Preview the audio** - Use playback controls or click the waveform to seek
3. **Choose a backend** - The **Model** dropdown defaults to Custom (the project's Whisper-CTC model) and can switch to Allosaurus if the custom model can't load
4. **Choose a shape set** - Preston Blair, Rhubarb, Fleming & Dobbs, or CMU-39 in the **Shapes** dropdown; the preview updates immediately
5. **Choose an export target** - Pick a format in the **Format** dropdown or use **File → Export**
6. **Process the audio** - Click "Process Audio" to run phoneme recognition
7. **Review the output** - Watch the mouth shape preview during playback
8. **Export** - Save the current target, or use **File → Export → Papagayo image sequence**

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+O` | Open audio file |
| `Ctrl+S` | Save output |
| `Space` | Play/Pause |
| `+` | Zoom in |
| `-` | Zoom out |
| `0` | Fit all (reset zoom) |

## Roadmap

- [x] Basic GUI with DearPyGui
- [x] Automatic lip-sync using Allosaurus
- [x] Audio waveform visualization
- [x] Zoomable/scrollable waveform
- [x] Real-time mouth shape preview with images
- [x] Moho timesheet export (.dat)
- [x] Keyboard shortcuts
- [x] Custom model support (Whisper-CTC backend — see below)
- [x] Boundary-aware custom model training (MFA-aligned LibriSpeech)
- [x] 10 ms output with frame-level CE + CTC (L2-balanced default, boundary F1 0.978)
- [x] Rhubarb TSV / XML / JSON / DAT export (A–H/X, optional Preston names)
- [x] Papagayo-NG Moho / ALELO / JSON / images / PGO / PG2 export
- [x] Preston Blair, Rhubarb, Fleming & Dobbs, and CMU-39 shape/phoneme sets
- [ ] Toei XDTS and other vendor-specific export formats
- [ ] Editable timeline for manual corrections
- [ ] Custom phoneme-to-mouth-shape mappings
- [ ] Batch processing multiple files
- [x] Common Voice robustness training (robustness checkpoint `phase3c`)
- [ ] ONNX/TensorRT export + realtime streaming

## Phoneme Backends

Pick the recognizer from the **Model** dropdown in the app toolbar:

- **Custom** (default) — the project's own Whisper-encoder + CTC model. Requires
  a trained checkpoint; the app auto-resolves `train/checkpoints/phase2_l2/best.pt`
  → `phase3c/best.pt` → `phase2/best.pt` → `phase1/best.pt` → the legacy
  `best.pt`; override with `PARAKEET_MODEL_CKPT`. If the custom model can't load
  or errors, the app **falls back to Allosaurus** automatically. Audio longer
  than Whisper's 30 s window is processed in chunks, so long lines are no longer
  cut off. Checkpoints declare their frame rate (20 or 10 ms) and inference
  adapts automatically.
- **Allosaurus** — pretrained fallback, no setup required. Non-WAV input is
  transcoded automatically; unknown IPA symbols fall back to their base phone
  instead of a closed mouth; an empty recognition raises a visible error.

Both backends share one mouth-shape pipeline (`src/parakeet_lipsync/mouth_shapes.py`):
phonemes → Preston-Blair shapes → merge adjacent → **70 ms minimum duration** →
gaps filled with `rest`. CTC durations come from **peak-midpoint boundaries**
(`train/models/decoder.py: refine_segments`) because raw argmax spans are 1-2
frame spikes, not durations (measured: 72 % of phones were a single 20 ms
frame; churn drops 5.3 → ~4 mouth changes/s).

```bash
uv sync
uv run parakeet
```

### Model status

The custom Whisper-CTC model has been trained end-to-end:

| Checkpoint | Training data | Evaluation |
|------------|---------------|------------|
| `phase1` (legacy recipe) | speechocean762 | 0.2656 L2 test |
| `phase1` | speechocean762 | **0.2650 L2 dev / 0.2827 L2 test** |
| Legacy `best.pt` | speechocean762 + MFA-aligned LibriSpeech train-clean-100 | 0.2301 L2 test |
| `phase2` (native-focused) | same + 10 ms / frame-CE / augmentation | **0.0943 native aligned dev** / 0.5315 L2 test |
| `phase2_l2` (balanced, default) | + MFA-aligned speechocean762, 2× oversample, CTC 1.0 / CE 0.75 | **0.0986 native aligned dev** / **0.3579 L2 test** |
| `phase3c` (Common Voice CTC-only) | + Common Voice 17 EN ~95 h | 0.0964 native dev / **0.3343 L2 test** / CV F1 0.923 (argmax) |

The default recipe uses 10 ms output, frame-level CE from MFA boundaries +
auxiliary CTC, SpecAugment, and speed perturbation. The L2-balanced checkpoint is
the default: **native boundary F1@20 ms 0.978**, boundary error 24.6 ms, PER
0.0986, and L2 test PER 0.3579 (improved from 0.5315). The Common Voice
robustness variant (`train/checkpoints/phase3c/best.pt`) reaches L2 **0.3343**
and CV F1@20 ms **0.923**, at a native F1 cost (0.978 → 0.924), so `phase2_l2`
remains the app default. The native-only checkpoint is at
`train/checkpoints/phase2/best.pt`, and the old L2-friendly model remains at
`train/checkpoints/best.pt`. The old checkpoint's aligned-dev score is not
comparable (it trained on the full train-clean-100, including that dev set).

PER is measured on accented L2 English, so it is not directly comparable to
native-English benchmarks. Boundary error/F1 and realtime factor are wired up
(`train/scripts/eval_boundaries.py`, `train/scripts/compare_backends.py`) and
boundary metrics are logged during training when an aligned dev set is
configured.

Training datasets and checkpoints are gitignored (`train/data/`,
`train/checkpoints/`), so the aligned corpora must be regenerated from the
runbook before retraining/evaluation. New runs write to run-specific directories
under `train/checkpoints/`; legacy checkpoints are preserved.

## Export Targets & Shape Sets

The toolbar has **Shapes**, **Format**, and **Rhubarb** (extended-shape) dropdowns.
`File → Export` exposes every target directly.

### Shape / phoneme sets

| Set | Shapes | Notes |
|---|---|---|
| **Preston Blair** | `AI E FV L MBP O U WQ etc rest` | app default and recognizer output |
| **Rhubarb** | `A B C D E F G H` + `X/rest` | G/H/X are Rhubarb's optional extended shapes |
| **Fleming & Dobbs** | `MBP NLTDR FV TH GK SH O EHSZ AA IY rest` | Papagayo-NG's 11-shape set |
| **CMU-39** | 39 ARPABET phones + `rest` | Papagayo-NG's phoneme image set; since recognizers emit visemes, this is a viseme→representative-phone projection |

The Rhubarb **extended** dropdown accepts any subset of `G`, `H`, `X`
(`GHX`, `GH`, `GX`, `HX`, `G`, `H`, `X`, or `none`). When a shape is disabled,
Rhubarb exports substitute the nearest basic shape (G→B, H→C, rest→A).

The Papagayo-NG mouth images for Rhubarb, Fleming & Dobbs, and CMU-39 live in
`resources/mouthSets/` (see its README for attribution). Missing target images
fall back to the equivalent Preston image, then `rest`.

### Rhubarb Lip Sync targets

- **TSV** – `timestamp<TAB>shape`, first line at `0.00`, final closed shape at clip end
- **XML** – `rhubarbResult` with `metadata` and `mouthCue` elements
- **JSON** – `metadata` + `mouthCues [{start, end, value}]`
- **DAT** – Moho/OpenToonz switch data (`MohoSwitch1`), A–H/X letters
- **DAT (Preston names)** – same file with `A→MBP, B→etc, C→E, D→AI, E→O, F→U, G→FV, H→L, X→rest`

Rhubarb formats always use the Rhubarb set regardless of the preview set.

### Papagayo-NG targets

- **Moho DAT** – `MohoSwitch1` using the selected shape-set names
- **ALELO timing** – `start_frame end_frame shape` (generic; Papagayo's native
  export uses a language dictionary, which this app does not bundle)
- **Voice JSON** – Papagayo-NG's voice object (`phrases → words → phonemes`)
- **Image sequence** – one image per shape span, named like Papagayo (`000123MBP.png`)
- **PGO project** – classic tab-indented Papagayo project text
- **PG2 project** – Papagayo-NG JSON project (`phoneme_set` set to the selected set)

## Tech Stack

- **GUI**: [DearPyGui](https://github.com/hoffstadt/DearPyGui)
- **Audio Processing**: [librosa](https://librosa.org/), [sounddevice](https://python-sounddevice.readthedocs.io/)
- **Phoneme Recognition**: [Allosaurus](https://github.com/xinjli/allosaurus) and a custom Whisper-encoder + CTC model (PyTorch, Hugging Face Transformers)

![Screenshot](resources/ss_rewrite.png)

## Acknowledgments

- [Papagayo-NG](https://github.com/morevnaproject/papagayo-ng) - Inspiration for design, UI, phoneme sets and mouth assets.
- [Yolo](https://yolo.sourceforge.net/) - Inspiration for UI/UX
- [Allosaurus](https://github.com/xinjli/allosaurus) - Phoneme recognition model
- Preston-Blair for the classic mouth shape system used in animation
