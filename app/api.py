"""FastAPI service: /health, /search, /answer, /frame, /stats. Run with `make api`."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from clipseek.answer.generate import answer_question
from clipseek.app.factory import make_retriever
from clipseek.config import load_config, path_of
from clipseek.retrieve.retriever import MODES

app = FastAPI(
    title="ClipSeek",
    description="Multimodal search and Q&A over video collections. "
                "Search by what is said (speech) and what is shown (frames, slides, diagrams).",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _state():
    cfg = load_config()
    return cfg, make_retriever(cfg)


class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural-language search query")
    mode: str = Field("fused", description=f"Search mode: {', '.join(sorted(MODES))}")
    top_k: int = Field(5, ge=1, le=50, description="Number of results")
    rerank: bool = Field(False, description="Apply cross-encoder reranking")


class AnswerRequest(BaseModel):
    question: str = Field(..., description="Question to answer from the video evidence")
    mode: str = Field("fused", description="Search mode for retrieval")
    top_k: int = Field(5, ge=1, le=10, description="Number of contexts to retrieve")
    rerank: bool = Field(True, description="Apply cross-encoder reranking")


@app.get("/health", tags=["system"])
def health():
    """Health check with index statistics."""
    cfg, r = _state()
    return {
        "status": "ok",
        "videos": len(r.ix.videos),
        "chunks": len(r.ix.chunks),
        "frames": len(r.ix.frames),
        "signals": [s for s in ("bm25", "dense", "caption", "visual") if r.available(s)],
    }


@app.get("/stats", tags=["system"])
def stats():
    """Detailed corpus statistics."""
    cfg, r = _state()
    visual_only = sum(1 for c in r.ix.chunks if c.get("visual_only"))
    captioned_frames = sum(1 for f in r.ix.frames if f.get("caption", "").strip())
    return {
        "videos": len(r.ix.videos),
        "chunks": {"total": len(r.ix.chunks), "visual_only": visual_only,
                    "with_text": len(r.ix.chunks) - visual_only},
        "frames": {"total": len(r.ix.frames), "captioned": captioned_frames},
        "signals": {s: r.available(s) for s in ("bm25", "dense", "caption", "visual")},
        "config": {
            "chunking": {"window_s": cfg["chunking"]["window_s"], "stride_s": cfg["chunking"]["stride_s"]},
            "retrieval": {"depth": cfg["retrieval"]["depth"], "rrf_k": cfg["retrieval"]["rrf_k"]},
        },
    }


@app.get("/search", tags=["retrieval"])
def search(q: str, mode: str = "fused", k: int = Query(5, ge=1, le=50), rerank: bool = False):
    """Search the video corpus. Returns ranked moments with timestamps, speech text and frame captions."""
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {sorted(MODES)}")
    _, r = _state()
    t0 = time.perf_counter()
    hits = r.search_mode(q, mode, k, rerank)
    ms = round(1000 * (time.perf_counter() - t0), 1)
    return {
        "query": q,
        "mode": mode,
        "rerank": rerank,
        "latency_ms": ms,
        "skipped_signals": r.last_skipped,
        "hits": [asdict(h) for h in hits],
    }


@app.post("/answer", tags=["qa"])
def answer(req: AnswerRequest):
    """Answer a question using retrieved video evidence. Returns a grounded answer with citations."""
    if req.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {sorted(MODES)}")
    cfg, r = _state()
    t0 = time.perf_counter()
    hits = r.search_mode(req.question, req.mode, req.top_k, req.rerank)
    retrieval_ms = round(1000 * (time.perf_counter() - t0), 1)

    t1 = time.perf_counter()
    result = answer_question(req.question, hits, cfg)
    answer_ms = round(1000 * (time.perf_counter() - t1), 1)

    return {
        **result,
        "latency": {"retrieval_ms": retrieval_ms, "answer_ms": answer_ms},
    }


@app.get("/frame", tags=["media"])
def frame(path: str):
    """Serve a keyframe image, only from inside the processed-data directory."""
    cfg, _ = _state()
    root = path_of(cfg, "processed_dir").resolve()
    target = Path(path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "frame not found")
    return FileResponse(target, media_type="image/jpeg")


@app.get("/videos", tags=["media"])
def list_videos():
    """List all indexed videos."""
    _, r = _state()
    return {
        "videos": [
            {"id": vid, "path": path}
            for vid, path in sorted(r.ix.videos.items())
        ]
    }
