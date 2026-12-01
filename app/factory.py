"""Build a ready-to-use Retriever from the config (shared by CLI, API and UI)."""
from __future__ import annotations

from clipseek.config import Cfg
from clipseek.index.build import load_index
from clipseek.index.embedders import get_image_embedder, get_text_embedder
from clipseek.retrieve.rerank import CrossEncoderReranker
from clipseek.retrieve.retriever import Retriever


def make_retriever(cfg: Cfg, with_reranker: bool = True) -> Retriever:
    index = load_index(cfg)
    image_embedder = get_image_embedder(cfg) if index.visual is not None else None
    r = cfg["retrieval"]
    return Retriever(
        index,
        get_text_embedder(cfg),
        image_embedder,
        CrossEncoderReranker(r["reranker_model"]) if with_reranker else None,
        depth=r["depth"],
        rrf_k=r["rrf_k"],
        rerank_depth=r["rerank_depth"],
    )
