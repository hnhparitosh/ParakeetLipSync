"""CTC frame segments -> phoneme timeline.

Converts CTC segments to seconds using the checkpoint's frame rate (20 ms for
Whisper's native 50 fps, or 10 ms for upsampled 100 fps). By default
segments are first refined with ``refine_segments`` (peak-midpoint boundaries)
because raw argmax spans are 1-2 frame spikes, not durations (see
models/decoder.py). Produces the canonical [{symbol, start, end}] phoneme
timeline.
"""

from __future__ import annotations

from collections.abc import Sequence

from train.models.decoder import Segment, refine_segments

FRAME_DURATION = 0.02  # legacy default; callers pass the checkpoint's hop


def frames_to_timeline(
    segments: Sequence[Segment],
    vocab: dict,
    frame_duration: float = FRAME_DURATION,
    total_frames: int | None = None,
    refine: bool = True,
) -> list[dict]:
    """CTC segments -> [{symbol, start, end}] timeline (seconds).

    Args:
        segments: greedy CTC segments (token, start_frame, end_frame_exclusive).
        vocab: phoneme vocab with "symbols".
        frame_duration: seconds per encoder frame (0.02 for whisper-base).
        total_frames: real frame count of the clip; required when ``refine``
            is True so the refined spans cover the full audio. Defaults to the
            last segment end when omitted.
        refine: apply peak-midpoint boundary refinement (default True).
    """
    symbols = vocab["symbols"]
    if refine:
        total = total_frames if total_frames is not None else (segments[-1][2] if segments else 0)
        segments = refine_segments(segments, total)
    timeline: list[dict] = []
    for token_id, start_frame, end_frame in segments:
        timeline.append(
            {
                "symbol": symbols[token_id],
                "start": round(start_frame * frame_duration, 3),
                "end": round(end_frame * frame_duration, 3),
            }
        )
    return timeline
