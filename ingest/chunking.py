"""Turn transcript segments into overlapping time windows."""
from __future__ import annotations

from bisect import bisect_left

from clipseek.schema import Chunk, Segment


def chunk_segments(
    segments: list[Segment],
    window_s: float = 30.0,
    stride_s: float = 15.0,
    min_chars: int = 20,
) -> list[Chunk]:
    """Slide a window over the transcript and join the segments inside it.

    A segment belongs to a window when its midpoint falls inside it. The chunk's
    span is the real extent of those segments, not the nominal window, so the
    timestamps we later return point at actual speech.
    """
    if window_s <= 0 or stride_s <= 0:
        raise ValueError("window_s and stride_s must be positive")
    segs = sorted(segments, key=lambda s: s.start)
    if not segs:
        return []

    mids = [(s.start + s.end) / 2 for s in segs]
    end_t = max(s.end for s in segs)

    chunks: list[Chunk] = []
    seen: set[tuple[int, int]] = set()
    t = 0.0
    while t < end_t:
        lo = bisect_left(mids, t)
        hi = bisect_left(mids, t + window_s)
        if hi > lo and (lo, hi) not in seen:
            seen.add((lo, hi))
            sel = segs[lo:hi]
            text = " ".join(s.text.strip() for s in sel).strip()
            if len(text) >= min_chars:
                chunks.append(
                    Chunk(
                        start=round(min(s.start for s in sel), 2),
                        end=round(max(s.end for s in sel), 2),
                        text=text,
                    )
                )
        t += stride_s
    return chunks
