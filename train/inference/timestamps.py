"""CTC frame segments -> phoneme timeline.

Converts frame-aligned CTC segments to seconds using the Whisper encoder frame
rate (50 fps => 0.02 s/frame). Produces the canonical [{symbol, start, end}]
phoneme timeline.
"""

from __future__ import annotations

from typing import Sequence

from train.models.decoder import Segment

FRAME_DURATION = 0.02  # whisper-base encoder: 50 fps


def frames_to_timeline(
    segments: Sequence[Segment],
    vocab: dict,
    frame_duration: float = FRAME_DURATION,
) -> list[dict]:
    symbols = vocab["symbols"]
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
