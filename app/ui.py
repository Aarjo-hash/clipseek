"""Streamlit demo: search a video collection and jump to the exact moment. Run with `make ui`."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from clipseek.answer.generate import answer_question
from clipseek.app.factory import make_retriever
from clipseek.config import load_config, path_of
from clipseek.retrieve.retriever import MODES
from clipseek.schema import fmt_ts

st.set_page_config(page_title="ClipSeek", page_icon="🔍", layout="wide")

# ---- CSS ----------------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .hit-card { border: 1px solid #e0e0e0; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; }
    .hit-score { color: #666; font-size: 0.85em; }
    .citation { background: #f0f7ff; border-radius: 4px; padding: 2px 6px; font-family: monospace; font-size: 0.85em; }
    .abstain-box { background: #fff3cd; border: 1px solid #ffc107; border-radius: 8px; padding: 1rem; }
    .answer-box { background: #d4edda; border: 1px solid #28a745; border-radius: 8px; padding: 1rem; }
    div[data-testid="stMetric"] { background: #f8f9fa; border-radius: 8px; padding: 0.5rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def _load():
    cfg = load_config()
    return cfg, make_retriever(cfg)


cfg, retriever = _load()

# ---- Header -------------------------------------------------------------
st.title("🔍 ClipSeek")
st.caption("Search what is said and what is shown in your videos.")

# ---- Corpus info ---------------------------------------------------------
with st.expander("📊 Corpus info", expanded=False):
    n_chunks = len(retriever.ix.chunks)
    n_frames = len(retriever.ix.frames)
    n_videos = len(retriever.ix.videos)
    available = [s for s in ("bm25", "dense", "caption", "visual") if retriever.available(s)]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Videos", n_videos)
    col2.metric("Chunks", n_chunks)
    col3.metric("Frames", n_frames)
    col4.metric("Signals", len(available))
    st.caption(f"Active signals: {', '.join(available)}")

# ---- Sidebar -------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    mode = st.selectbox(
        "Search mode",
        list(MODES),
        index=list(MODES).index("fused"),
        help="Which retrieval signals to combine. 'fused' uses all available signals.",
    )
    rerank = st.toggle("Cross-encoder rerank", value=True, help="Reranks fused candidates with BAAI/bge-reranker-base")
    top_k = st.slider("Max results", 1, 10, 5)
    want_answer = st.toggle(
        "Generate answer",
        value=False,
        help="Uses Claude to answer the question from retrieved evidence. Needs ANTHROPIC_API_KEY.",
    )

    st.divider()
    st.header("ℹ️ About")
    st.markdown(
        "ClipSeek finds the exact moment in a video where something is said or shown. "
        "It combines speech transcripts, scene-change keyframes, and frame captions "
        "into four retrieval signals, fused with RRF."
    )
    st.markdown(
        f"**Architecture**: 4 signals → RRF → cross-encoder rerank → grounded answer"
    )

# ---- Search bar ----------------------------------------------------------
query = st.text_input(
    "Ask something about your videos",
    placeholder="e.g., 'Where is the LSTM cell diagram?' or 'What does the instructor say about backpropagation?'",
)

if query:
    # Run retrieval
    with st.spinner("Searching..."):
        hits = retriever.search_mode(query, mode, top_k, rerank)

    if retriever.last_skipped:
        st.info(f"⚠️ Skipped unavailable signals: {', '.join(retriever.last_skipped)}")

    # ---- Answer ----------------------------------------------------------
    if want_answer:
        with st.spinner("Generating grounded answer..."):
            res = answer_question(query, hits, cfg)

        if res["abstained"]:
            st.markdown(
                f'<div class="abstain-box">⚠️ <strong>No confident answer</strong><br>{res["answer"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            # Format citations as clickable links
            answer_text = res["answer"]
            st.markdown(
                f'<div class="answer-box">✅ <strong>Answer</strong><br>{answer_text}</div>',
                unsafe_allow_html=True,
            )
            if res["citations"]:
                cite_parts = [f'`{c["video_id"]} @ {c["ts"]}`' for c in res["citations"]]
                st.caption("Sources: " + " · ".join(cite_parts))

    # ---- Results ---------------------------------------------------------
    st.subheader(f"📌 {len(hits)} result{'s' if len(hits) != 1 else ''}")

    for i, h in enumerate(hits, start=1):
        with st.container(border=True):
            # Header row
            ts_range = f"{fmt_ts(h.start)} – {fmt_ts(h.end)}"
            st.markdown(
                f"**{i}. {h.video_id}** &nbsp; `{ts_range}` &nbsp; "
                f'<span class="hit-score">score {h.score:.3f}</span>',
                unsafe_allow_html=True,
            )

            # Two-column layout: video/text on left, frames on right
            left, right = st.columns([3, 2])

            with left:
                # Video player
                video_path = retriever.ix.videos.get(h.video_id, "")
                if video_path and Path(video_path).exists():
                    st.video(video_path, start_time=int(h.start))
                elif video_path:
                    st.caption(f"📁 Video file: {video_path}")

                # Speech transcript
                if h.text:
                    st.markdown("**🎙️ Speech:**")
                    st.markdown(f"> {h.text}")

            with right:
                # Keyframes
                if h.frame_paths:
                    for p in h.frame_paths:
                        if Path(p).exists():
                            st.image(p, use_container_width=True)

                # Frame captions
                if h.captions:
                    st.markdown("**📸 On screen:**")
                    for c in h.captions:
                        st.caption(c)

elif not query:
    # Empty state
    st.markdown("---")
    st.markdown(
        "### 💡 Try searching for:\n"
        "- A spoken concept: *\"backpropagation and gradients\"*\n"
        "- Something on screen: *\"LSTM cell diagram\"*\n"
        "- A specific moment: *\"when does the instructor introduce dropout?\"*"
    )

    # Show recent processed videos
    processed = path_of(cfg, "processed_dir")
    if processed.exists():
        vids = [d.name for d in sorted(processed.iterdir()) if d.is_dir() and (d / "chunks.json").exists()]
        if vids:
            st.markdown(f"**Indexed videos:** {', '.join(vids)}")
