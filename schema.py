"""Plain data containers shared across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Segment:
    """One transcript segment from the speech recognizer."""

    start: float
    end: float
    text: str


@dataclass
class Chunk:
    """A time window of speech, the unit that text search ranks."""

    start: float
    end: float
    text: str


@dataclass
class Hit:
    """One retrieved moment in a video."""

    video_id: str
    chunk_id: int
    start: float
    end: float
    score: float
    text: str
    captions: list[str] = field(default_factory=list)
    frame_paths: list[str] = field(default_factory=list)

    def span(self) -> tuple[str, float, float]:
        return (self.video_id, self.start, self.end)


def fmt_ts(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"
