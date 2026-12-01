"""Search over the index with any mix of signals, optional fusion and reranking."""
from __future__ import annotations

from clipseek.index.build import IndexBundle
from clipseek.log import get_logger
from clipseek.retrieve.fusion import rrf
from clipseek.retrieve.rerank import Reranker
from clipseek.schema import Hit

log = get_logger(__name__)

SIGNALS = ("bm25", "dense", "caption", "visual")
MODES = {
    "bm25": ("bm25",),
    "dense": ("dense",),
    "text": ("bm25", "dense"),
    "caption": ("caption",),
    "visual": ("visual",),
    "fused": SIGNALS,
}


class Retriever:
    def __init__(
        self,
        index: IndexBundle,
        text_embedder,
        image_embedder=None,
        reranker: Reranker | None = None,
        depth: int = 50,
        rrf_k: int = 60,
        rerank_depth: int = 30,
        frames_per_hit: int = 3,
    ):
        self.ix = index
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.reranker = reranker
        self.depth, self.rrf_k, self.rerank_depth = depth, rrf_k, rerank_depth
        self.frames_per_hit = frames_per_hit
        self.last_skipped: list[str] = []

    # -- signals ---------------------------------------------------------
    def available(self, signal: str) -> bool:
        ix = self.ix
        if signal == "bm25":
            return ix.bm25 is not None
        if signal == "dense":
            return ix.dense is not None
        if signal == "caption":
            return ix.caption is not None
        if signal == "visual":
            return ix.visual is not None and self.image_embedder is not None
        raise ValueError(f"Unknown signal: {signal}")

    def _ranking(self, signal: str, query: str) -> list[int]:
        """Ranked chunk ids for one signal."""
        ix = self.ix
        if signal == "bm25":
            return [i for i, _ in ix.bm25.search(query, self.depth)]
        if signal == "dense":
            q = self.text_embedder.embed_queries([query])[0]
            return [i for i, _ in ix.dense.search(q, self.depth)]
        if signal == "caption":
            q = self.text_embedder.embed_queries([query])[0]
            frame_ids = [i for i, _ in ix.caption.search(q, self.depth)]
        elif signal == "visual":
            q = self.image_embedder.embed_queries([query])[0]
            frame_ids = [i for i, _ in ix.visual.search(q, self.depth)]
        else:
            raise ValueError(f"Unknown signal: {signal}")
        return [ix.frames[f]["chunk"] for f in frame_ids]

    # -- hits ------------------------------------------------------------
    def _doc_text(self, chunk_id: int) -> str:
        text = self.ix.chunks[chunk_id]["text"]
        caps = [self.ix.frames[f]["caption"] for f in self.ix.chunk_frames.get(chunk_id, [])]
        caps = [c for c in caps if c]
        return (text + " " + " ".join(caps[: self.frames_per_hit])).strip()

    def _make_hit(self, chunk_id: int, score: float) -> Hit:
        ix = self.ix
        c = ix.chunks[chunk_id]
        fids = ix.chunk_frames.get(chunk_id, [])
        if len(fids) > self.frames_per_hit:
            step = len(fids) / self.frames_per_hit
            fids = [fids[int(i * step)] for i in range(self.frames_per_hit)]
        root = ix.frames_root
        return Hit(
            video_id=c["video_id"],
            chunk_id=chunk_id,
            start=c["start"],
            end=c["end"],
            score=score,
            text=c["text"],
            captions=[ix.frames[f]["caption"] for f in fids if ix.frames[f]["caption"]],
            frame_paths=[str(root / ix.frames[f]["path"]) if root else ix.frames[f]["path"] for f in fids],
        )

    # -- public API ------------------------------------------------------
    def search(
        self,
        query: str,
        signals: tuple[str, ...] | list[str] = SIGNALS,
        top_k: int = 5,
        rerank: bool = False,
    ) -> list[Hit]:
        used = [s for s in signals if self.available(s)]
        self.last_skipped = [s for s in signals if s not in used]
        if self.last_skipped:
            log.debug("skipped unavailable signals: %s", self.last_skipped)
        if not used:
            raise ValueError(f"None of the requested signals are available: {list(signals)}")

        log.debug("searching with signals=%s, top_k=%d, rerank=%s", used, top_k, rerank)
        rankings = [self._ranking(s, query) for s in used]
        fused = rrf(rankings, k=self.rrf_k)

        if rerank:
            if self.reranker is None:
                raise ValueError("rerank=True but no reranker was provided")
            cand = fused[: self.rerank_depth]
            log.debug("reranking %d candidates", len(cand))
            scores = self.reranker.score(query, [self._doc_text(c) for c, _ in cand])
            ordered = sorted(zip((c for c, _ in cand), scores), key=lambda x: -x[1])
            return [self._make_hit(c, s) for c, s in ordered[:top_k]]

        return [self._make_hit(c, s) for c, s in fused[:top_k]]

    def search_mode(self, query: str, mode: str = "fused", top_k: int = 5, rerank: bool = False):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        return self.search(query, MODES[mode], top_k, rerank)
