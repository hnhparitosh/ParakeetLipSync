---
license: mit
language:
- en
tags:
- onnx
- whisper
- ctc
- phoneme-recognition
- lip-sync
- animation
---

# Parakeet Lip Sync

Parakeet Lip Sync is an open-source automatic lip-syncing tool for 2D
animation. It analyzes audio recordings with its own compact custom
Whisper-encoder + CTC phoneme model (exported to ONNX) and generates
mouth-shape timings that can be exported for animation software.

## Model

**Release name:** `parakeet-lipsync-whisper-base-ctc-en-10ms`

The model is a Whisper-base encoder with a 2x learned upsampler and a linear
CTC phoneme head, trained for English 2D lip-sync animation. The ONNX graph is
`parakeet-lipsync-whisper-base-ctc-en-10ms.onnx` in the Hugging Face repository;
it maps `input_features` `[batch, 80, 3000]` (16 kHz log-mel, 30 s window,
25 ms FFT/hop 10 ms) to `logits` `[batch, 3000, 41]` (10 ms output). Vocabulary and metadata are in
`src/parakeet_lipsync/resources/config.json`,
`src/parakeet_lipsync/resources/preprocessor_config.json`, and
`src/parakeet_lipsync/resources/vocab/` (`phoneme_vocab.json`,
`viseme_map.json`).

```python
# minimal full pipeline: see inference_example.py
python src/parakeet_lipsync/inference_example.py audio.wav
```

See `src/parakeet_lipsync/resources/NOTICE.md` for training-data and base-model attribution.

## Features

- **Custom Whisper-CTC ONNX model** — phoneme recognition via ONNX Runtime
- **Real-time waveform visualization** with zoom/scroll and click-to-seek
- **Live mouth shape preview** during playback
- **Shape / phoneme sets** — Preston Blair, Rhubarb (A–H + X), Fleming &
  Dobbs, and CMU-39
- **Export targets**:
  - Parakeet text
  - Rhubarb TSV / XML / JSON / DAT
  - Papagayo-NG Moho DAT, ALELO timing, voice JSON, image sequence, `.pgo`
    and `.pg2` project files
- **Keyboard shortcuts** for efficient workflow
- **Cross-platform** — built with DearPyGui

## Installation

```bash
# Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/
git clone https://github.com/hnhparitosh/ParakeetLipSync.git
cd parakeet_lipsync
uv sync
uv run parakeet
```

On first use the app downloads `parakeet-lipsync-whisper-base-ctc-en-10ms.onnx`
from the [Hugging Face model repo](https://huggingface.co/hnhparitosh/ParakeetLipSync)
and caches it in `~/.cache/parakeet-lipsync/` (override with
`PARAKEET_CACHE_DIR`). Set `HF_TOKEN` if the model repo requires authentication,
or `PARAKEET_MODEL_ONNX=/path/to/model.onnx` to use a local file. See
[`train/README.md`](train/README.md) for training and ONNX export
instructions.

## Usage

1. **Open an audio file** (`Ctrl+O`) — WAV and MP3 are supported
2. **Play / seek** using the transport controls or by clicking the waveform
3. **Choose a shape set and format** in the toolbar (or use **File → Export**)
4. **Process the audio** — click **Process Audio**
5. **Review the output** while watching the mouth shape preview
6. **Export** in the selected target format

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+O` | Open audio file |
| `Ctrl+S` | Save output |
| `Space` | Play/Pause |
| `+` | Zoom in |
| `-` | Zoom out |
| `0` | Fit all (reset zoom) |

## Export Targets & Shape Sets

The toolbar has **Shapes**, **Format**, and **Rhubarb** (extended-shape)
dropdowns. `File → Export` exposes every target directly.

| Shape set | Shapes |
|---|---|
| **Preston Blair** | `AI E FV L MBP O U WQ etc rest` |
| **Rhubarb** | `A B C D E F G H` + `X/rest` |
| **Fleming & Dobbs** | `MBP NLTDR FV TH GK SH O EHSZ AA IY rest` |
| **CMU-39** | 39 ARPABET phones + `rest` |

The Rhubarb **extended** dropdown accepts any subset of `G`, `H`, `X`
(`GHX`, `GH`, `GX`, `HX`, `G`, `H`, `X`, or `none`); disabled shapes fall back
to the nearest basic shape. Papagayo-NG mouth images live in
`src/parakeet_lipsync/resources/mouthSets/` (see its README for attribution).

Export formats:

- **Rhubarb**: TSV, XML, JSON, DAT (A–H/X), DAT with Preston names
- **Papagayo-NG**: Moho DAT, ALELO timing, voice JSON, image sequence,
  PGO project, PG2 project

## Tech Stack

- **GUI**: [DearPyGui](https://github.com/hoffstadt/DearPyGui)
- **Audio**: [soundfile](https://python-soundfile.readthedocs.io/), [soxr](https://python-soxr.readthedocs.io/), [sounddevice](https://python-sounddevice.readthedocs.io/)
- **Inference**: [ONNX Runtime](https://onnxruntime.ai/) — custom Whisper-CTC model
- **Training** (separate env): PyTorch + Hugging Face Transformers, see
  [`train/README.md`](train/README.md)

![Screenshot](assets/ss_dearpygui.png)

## Acknowledgments

- [Papagayo-NG](https://github.com/morevnaproject/papagayo-ng) — inspiration,
  phoneme sets, and mouth assets
- [Papagayo](https://github.com/gilesa/papagayo) — original Preston Blair mouth assets
- [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) — inspiration and extended mouth shapes
- [Yolo](https://yolo.sourceforge.net/) — UI/UX inspiration
- Preston Blair — classic mouth shape system

## Mouth Shape Asset Attributions

The mouth-shape images are third-party assets and retain their original
licenses (see `src/parakeet_lipsync/resources/GPL-2.0.txt`):

- `src/parakeet_lipsync/resources/mouthShapes/` — Preston Blair set from
  [Papagayo](https://github.com/gilesa/papagayo) (`rsrc/mouths/1 - Mouth 1`),
  GPL-2.0.
- `src/parakeet_lipsync/resources/mouthSets/rhubarb/` — Rhubarb A–H/X set from
  [Papagayo-NG](https://github.com/morevnaproject-org/papagayo-ng)
  (`rsrc/mouths/8 - Rhubarb`), GPL-2.0.
- `src/parakeet_lipsync/resources/mouthSets/fleming_dobbs/` — Fleming & Dobbs set from
  Papagayo-NG (`rsrc/mouths/5 - Fleming and Dobbs`), GPL-2.0.
- `src/parakeet_lipsync/resources/mouthSets/cmu39/` — CMU-39 set from Papagayo-NG
  (`rsrc/mouths/9 - Hunanbean @ 100% (CMU39)`), contributed by Hunanbean;
  GPL-2.0.

## License

The project's own code is MIT-licensed (see [`LICENSE`](LICENSE)). The bundled
Papagayo/Papagayo-NG mouth-shape images remain GPL-2.0 and require separate
compliance; see [`src/parakeet_lipsync/resources/GPL-2.0.txt`](src/parakeet_lipsync/resources/GPL-2.0.txt).
