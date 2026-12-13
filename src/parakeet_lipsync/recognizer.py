"""Phoneme recognition using the Allosaurus model.

Pipeline: Allosaurus IPA phones -> Preston-Blair mouth shapes via
``ipa_preston_blair.json`` (+ runtime fallback for the diacritics Allosaurus
adds), then the shared timeline post-processing in ``mouth_shapes`` (merge,
minimum duration, gap fill) — the same rules the Whisper-CTC backend uses, so
the two backends are comparable and neither flickers.

Notes:
  * Allosaurus only accepts ``.wav`` input; non-WAV files are transcoded to a
    temporary 16 kHz mono WAV.
  * If the model returns no phones for a clip (observed on short/quiet audio),
    a ``RuntimeError`` is raised instead of silently producing an empty
    timeline — the app surfaces it through ``on_error``.
"""

import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from parakeet_lipsync.models import PhonemeStep, RecognitionResult
from parakeet_lipsync.mouth_shapes import (
    DEFAULT_MIN_SHAPE_DURATION,
    build_shape_timeline,
    ipa_to_shape,
    load_ipa_map,
)

_SAMPLE_RATE = 16000


def _as_wav(audio_path: str) -> tuple[str, bool]:
    """Return (wav_path, needs_cleanup). Allosaurus requires a .wav suffix."""
    if audio_path.lower().endswith(".wav"):
        return audio_path, False
    import librosa
    import soundfile as sf

    audio, _ = librosa.load(audio_path, sr=_SAMPLE_RATE, mono=True)
    # kept open on purpose: Allosaurus reads it, then we unlink it below
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)  # noqa: SIM115
    sf.write(tmp.name, audio, _SAMPLE_RATE)
    return tmp.name, True


class PhonemeRecognizer:
    """Handles phoneme recognition and conversion to mouth shapes."""

    def __init__(self, ipa_map_path: Path | None = None):
        self._model = None
        self._is_processing = False
        self._worker_thread: threading.Thread | None = None
        self._ipa_map = load_ipa_map(ipa_map_path) if ipa_map_path else None

    def _load_model(self):
        """Lazy load the Allosaurus model."""
        if self._model is None:
            print("Loading Allosaurus model...")
            from allosaurus.app import read_recognizer

            self._model = read_recognizer()
            print("Model loaded.")

    def _parse_ipa_output(self, ipa_output: str, total_duration: float) -> RecognitionResult:
        """Parse Allosaurus IPA output -> RecognitionResult of mouth shapes.

        Allosaurus emits "start duration phoneme" lines with uniform ~45 ms
        durations (its decode has no duration model), so the shared
        minimum-duration merge in ``build_shape_timeline`` does the smoothing.
        """
        ipa_map = self._ipa_map or load_ipa_map()
        spans: list[tuple[str, float, float]] = []
        for line in ipa_output.strip().split("\n"):
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, dur = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            shape = ipa_to_shape(parts[2], ipa_map)
            spans.append((shape, start, start + dur))

        result = RecognitionResult()
        for shape, start, end in build_shape_timeline(
            spans, total_duration, DEFAULT_MIN_SHAPE_DURATION
        ):
            result.add_step(
                PhonemeStep(start_time=start, duration=round(end - start, 4), mouth_shape=shape)
            )
        return result

    def recognize(self, audio_path: str) -> RecognitionResult:
        """Synchronously recognize phonemes from audio file.

        Args:
            audio_path: Path to the audio file

        Returns:
            RecognitionResult containing mouth shapes with timestamps

        Raises:
            FileNotFoundError: if the audio file does not exist
            RuntimeError: if the backend produces no phonemes for this clip
        """
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self._load_model()
        assert self._model is not None  # set by _load_model
        import librosa

        total_duration = librosa.get_duration(path=audio_path)
        wav, cleanup = _as_wav(audio_path)
        try:
            ipa_output = self._model.recognize(wav, timestamp=True)
        finally:
            if cleanup:
                os.unlink(wav)

        result = self._parse_ipa_output(ipa_output, total_duration)
        if len(result) == 0 or all(s.mouth_shape == "rest" for s in result.steps):
            raise RuntimeError(
                f"Allosaurus returned no phonemes for '{Path(audio_path).name}'. "
                "The clip may be too short or too quiet; try the Custom backend."
            )
        return result

    def recognize_async(
        self,
        audio_path: str,
        on_complete: Callable[[RecognitionResult], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Asynchronously recognize phonemes from audio file.

        Args:
            audio_path: Path to audio file
            on_complete: Callback with RecognitionResult
            on_error: Optional callback for errors
        """
        if self._is_processing:
            return

        def worker():
            self._is_processing = True
            try:
                result = self.recognize(audio_path)
                on_complete(result)
            except Exception as e:  # noqa: BLE001 - surfaced to caller/UI
                if on_error:
                    on_error(e)
                else:
                    print(f"Recognition error: {e}")
            finally:
                self._is_processing = False

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    @property
    def is_processing(self) -> bool:
        """Return True if recognition is in progress."""
        return self._is_processing
