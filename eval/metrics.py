"""Timestamp-aware retrieval metrics."""
from __future__ import annotations

from collections import defaultdict

Span = tuple[str, float, float]  # (video_id, start, end)


def span_hit(hit_start: float, hit_end: float, gt_start: float, gt_end: float, tol: float = 10.0) -> bool:
    """A retrieved span is correct if it overlaps the ground truth widened by tol seconds."""
    return hit_start <= gt_end + tol and hit_end >= gt_start - tol


def first_hit_rank(question: dict, ranked: list[Span], tol: float) -> int | None:
    """1-based rank of the first retrieved span that matches any ground-truth answer."""
    for rank, (vid, s, e) in enumerate(ranked, start=1):
        for a in question["answers"]:
            if vid == a.get("video_id", question.get("video_id")) and span_hit(
                s, e, a["start"], a["end"], tol
            ):
                return rank
    return None


def _aggregate(ranks: list[int | None], ks: tuple[int, ...]) -> dict:
    n = len(ranks)
    if n == 0:
        return {"n": 0, "recall": {k: 0.0 for k in ks}, "mrr": 0.0}
    return {
        "n": n,
        "recall": {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in ks},
        "mrr": sum(1.0 / r for r in ranks if r is not None) / n,
    }


def evaluate(
    questions: list[dict],
    ranked_by_qid: dict[str, list[Span]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
    tol: float = 10.0,
) -> dict:
    """Overall and per-question-type Recall@k and MRR."""
    ranks_all: list[int | None] = []
    ranks_by_type: dict[str, list[int | None]] = defaultdict(list)
    for q in questions:
        r = first_hit_rank(q, ranked_by_qid.get(q["id"], []), tol)
        ranks_all.append(r)
        ranks_by_type[q.get("type", "unknown")].append(r)
    out = _aggregate(ranks_all, ks)
    out["by_type"] = {t: _aggregate(rs, ks) for t, rs in sorted(ranks_by_type.items())}
    return out
