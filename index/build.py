"""Assemble per-video outputs into one searchable index."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from clipseek.config import Cfg, path_of
from clipseek.index.bm25 import BM25
from clipseek.index.store import VectorStore
from clipseek.log import get_logger

log = get_logger(__name__)


@dataclass
class IndexBundle:
    chunks: list[dict]            # {video_id, start, end, text, visual_only?}
    frames: list[dict]            # {video_id, t, path, caption, chunk}
    videos: dict[str, str]        # video_id -> video file path
    frames_root: Path | None = None
    dense: VectorStore | None = None      # chunk text embeddings, ids are chunk indices
    caption: VectorStore | None = None    # frame caption embeddings, ids are frame indices
    visual: VectorStore | None = None     # frame image embeddings, ids are frame indices
    bm25: BM25 | None = None
    chunk_frames: dict[int, list[int]] = field(default_factory=dict)

    def finalize(self) -> None:
        self.chunk_frames = {}
        for fi, fr in enumerate(self.frames):
            self.chunk_frames.setdefault(fr["chunk"], []).append(fi)
        if self.bm25 is None:
            self.bm25 = BM25([c["text"] for c in self.chunks])


def assemble(
    videos: dict[str, dict], slack: float = 5.0, half_window: float = 10.0
) -> tuple[list[dict], list[dict]]:
    """Merge chunks and frames from all videos into global lists.

    Frames far from any speech get a visual-only chunk, so a silent diagram can
    still be found. Each frame is then assigned to the chunk whose centre is nearest.
    """
    chunks: list[dict] = []
    frames: list[dict] = []
    for vid in sorted(videos):
        v = videos[vid]
        vch = [
            {"video_id": vid, "start": c["start"], "end": c["end"], "text": c["text"]}
            for c in v.get("chunks", [])
        ]
        vframes = sorted(v.get("frames", []), key=lambda f: f["t"])
        for f in vframes:
            if not any(c["start"] - slack <= f["t"] <= c["end"] + slack for c in vch):
                vch.append(
                    {
                        "video_id": vid,
                        "start": max(0.0, f["t"] - half_window),
                        "end": f["t"] + half_window,
                        "text": "",
                        "visual_only": True,
                    }
                )
        vch.sort(key=lambda c: (c["start"], c["end"]))
        base = len(chunks)
        chunks.extend(vch)
        for f in vframes:
            cands = [
                i for i in range(base, len(chunks))
                if chunks[i]["start"] - slack <= f["t"] <= chunks[i]["end"] + slack
            ]
            best = min(cands, key=lambda i: abs((chunks[i]["start"] + chunks[i]["end"]) / 2 - f["t"]))
            frames.append(
                {
                    "video_id": vid,
                    "t": f["t"],
                    "path": f["path"],
                    "caption": f.get("caption", ""),
                    "chunk": best,
                }
            )
    return chunks, frames


def build_from_videos(
    videos: dict[str, dict],
    text_embedder,
    image_embedder=None,
    frames_root: Path | None = None,
    slack: float = 5.0,
    half_window: float = 10.0,
) -> IndexBundle:
    chunks, frames = assemble(videos, slack, half_window)
    paths = {vid: v.get("video_path", "") for vid, v in videos.items()}
    bundle = IndexBundle(chunks=chunks, frames=frames, videos=paths, frames_root=frames_root)
    visual_only = sum(1 for c in chunks if c.get("visual_only"))
    log.info("assembled %d chunks (%d visual-only), %d frames from %d videos",
             len(chunks), visual_only, len(frames), len(videos))

    text_ids = [i for i, c in enumerate(chunks) if c["text"].strip()]
    if text_ids:
        log.info("embedding %d text chunks ...", len(text_ids))
        vecs = text_embedder.embed_docs([chunks[i]["text"] for i in text_ids])
        bundle.dense = VectorStore(vecs, text_ids)

    cap_ids = [i for i, f in enumerate(frames) if f["caption"].strip()]
    if cap_ids:
        log.info("embedding %d captions ...", len(cap_ids))
        vecs = text_embedder.embed_docs([frames[i]["caption"] for i in cap_ids])
        bundle.caption = VectorStore(vecs, cap_ids)

    if image_embedder is not None and frames and frames_root is not None:
        log.info("embedding %d frame images ...", len(frames))
        vecs = image_embedder.embed_images([frames_root / f["path"] for f in frames])
        bundle.visual = VectorStore(vecs, list(range(len(frames))))

    bundle.finalize()
    signals = [n for n in ("bm25", "dense", "caption", "visual") if getattr(bundle, n, None) is not None]
    log.info("index ready: signals = %s", ", ".join(signals))
    return bundle


def load_processed(processed_dir: Path) -> dict[str, dict]:
    videos: dict[str, dict] = {}
    for d in sorted(p for p in processed_dir.iterdir() if p.is_dir()):
        if not (d / "chunks.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        frames = json.loads((d / "frames.json").read_text()) if (d / "frames.json").exists() else []
        for f in frames:
            f["path"] = f"{d.name}/{f['path']}"   # relative to processed_dir
        videos[d.name] = {
            "chunks": json.loads((d / "chunks.json").read_text()),
            "frames": frames,
            "video_path": meta.get("video_path", ""),
        }
    return videos


def build_index(cfg: Cfg, text_embedder, image_embedder=None) -> IndexBundle:
    processed = path_of(cfg, "processed_dir")
    videos = load_processed(processed)
    if not videos:
        raise RuntimeError(f"No processed videos in {processed}. Run `clipseek ingest` first.")
    ix = cfg["index"]
    bundle = build_from_videos(
        videos, text_embedder, image_embedder, frames_root=processed,
        slack=ix["snap_slack_s"], half_window=ix["visual_only_half_window_s"],
    )
    save_index(bundle, path_of(cfg, "index_dir"))
    return bundle


def save_index(b: IndexBundle, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "chunks.json").write_text(json.dumps(b.chunks))
    (directory / "frames.json").write_text(json.dumps(b.frames))
    (directory / "videos.json").write_text(json.dumps(b.videos))
    for name in ("dense", "caption", "visual"):
        store = getattr(b, name)
        if store is not None:
            store.save(directory, name)


def load_index(cfg: Cfg) -> IndexBundle:
    d = path_of(cfg, "index_dir")
    if not (d / "chunks.json").exists():
        raise RuntimeError(f"No index at {d}. Run `clipseek index` first.")
    bundle = IndexBundle(
        chunks=json.loads((d / "chunks.json").read_text()),
        frames=json.loads((d / "frames.json").read_text()),
        videos=json.loads((d / "videos.json").read_text()),
        frames_root=path_of(cfg, "processed_dir"),
        dense=VectorStore.load(d, "dense"),
        caption=VectorStore.load(d, "caption"),
        visual=VectorStore.load(d, "visual"),
    )
    bundle.finalize()
    return bundle
