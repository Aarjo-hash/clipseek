"""Reciprocal rank fusion: combine rankings without needing comparable scores."""
from __future__ import annotations


def rrf(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[int, float]]:
    """Fuse ranked id lists. Each list contributes weight / (k + rank) per id.

    Duplicate ids inside one list only count once, at their best rank, so several
    frames from the same moment cannot out-vote other signals.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match rankings")
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        seen: set[int] = set()
        rank = 0
        for doc in ranking:
            if doc in seen:
                continue
            seen.add(doc)
            rank += 1
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
