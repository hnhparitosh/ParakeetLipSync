# Third-Party Notices and Attribution

Parakeet Lip Sync model code and weights are released under the MIT License
(see `LICENSE`). The model builds on the following third-party work and data:

## Base model
- **openai/whisper-base** — OpenAI Whisper, MIT License (code and model
  weights); Hugging Face model card metadata lists Apache-2.0. Copyright
  OpenAI. Cite Radford et al., 2022.

## Training data
- **speechocean762** — open-source non-native English pronunciation corpus;
  free for commercial and non-commercial use; Hugging Face dataset card lists
  Apache-2.0. Cite Zhang et al., "speechocean762: An Open-Source Non-native
  English Speech Corpus For Pronunciation Assessment", Interspeech 2021.
- **LibriSpeech train-clean-100** — CC BY 4.0 (OpenSLR SLR12,
  https://www.openslr.org/12/). Cite Panayotov et al., "LibriSpeech: An ASR
  Corpus Based on Public Domain Audio Books", ICASSP 2015. Audio was resampled
  and MFA-aligned for training.
- **Common Voice 17 English** — CC0 1.0 (Mozilla Common Voice; accessed via
  the `fixie-ai/common_voice_17_0` Hugging Face mirror). Cite Mozilla Common
  Voice 17.0. Respect Mozilla's terms: do not attempt to identify speakers or
  re-host the dataset.
- **Montreal Forced Aligner (MFA)** — software MIT; `english_us_arpa`
  acoustic and dictionary models CC BY 4.0. Cite McAuliffe & Sonderegger,
  "Montreal Forced Aligner: Trainable Text-Speech Alignment Using Kaldi",
  Interspeech 2017.

## Helpers
- **g2p-en** — Apache-2.0.
- **CMUdict** — BSD-2-Clause.
