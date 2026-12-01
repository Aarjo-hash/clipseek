"""Ingest one video: transcript, chunks, keyframes, captions. Every stage is cached on disk."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from clipseek.config import Cfg, path_of
from clipseek.ingest.captions import get_captioner
from clipseek.ingest.chunking import chunk_segments
from clipseek.log import get_logger
from clipseek.schema import Segment

log = get_logger(__name__)

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


def video_id_from_path(path: str | Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(path).stem).strip("_")


def find_videos(p: str | Path) -> list[Path]:
    p = Path(p)
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS)


def _read(path: Path):
    return json.loads(path.read_text())


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def ingest_video(
    video_path: str | Path,
    cfg: Cfg,
    force: bool = False,
    do_captions: bool = True,
) -> Path:
    from clipseek.ingest.keyframes import extract_keyframes
    from clipseek.ingest.transcribe import transcribe

    video_path = Path(video_path).resolve()
    vid = video_id_from_path(video_path)
    out = path_of(cfg, "processed_dir") / vid
    out.mkdir(parents=True, exist_ok=True)
    log.info("ingesting %s → %s", vid, out)

    # 1. transcript
    tpath = out / "transcript.json"
    if force or not tpath.exists():
        log.info("[%s] transcribing ...", vid)
        a = cfg["asr"]
        segs = transcribe(
            str(video_path), a["model_size"], a["device"], a["compute_type"],
            a["language"], a["vad_filter"],
        )
        _write(tpath, [asdict(s) for s in segs])
        log.info("[%s] transcript: %d segments", vid, len(segs))
    else:
        log.debug("[%s] transcript cached", vid)
    segments = [Segment(**d) for d in _read(tpath)]

    # 2. chunks (cheap, always recomputed so config changes take effect)
    c = cfg["chunking"]
    chunks = chunk_segments(segments, c["window_s"], c["stride_s"], c["min_chars"])
    _write(out / "chunks.json", [asdict(ch) for ch in chunks])
    log.info("[%s] %d chunks (window=%ds, stride=%ds)", vid, len(chunks), c["window_s"], c["stride_s"])

    # 3. keyframes
    fpath = out / "frames.json"
    mpath = out / "meta.json"
    if force or not fpath.exists() or not mpath.exists():
        log.info("[%s] extracting keyframes ...", vid)
        k = cfg["keyframes"]
        frames, info = extract_keyframes(
            str(video_path), out, k["sample_every_s"], k["diff_threshold"],
            k["min_gap_s"], k["max_gap_s"], k["max_side_px"],
        )
        _write(fpath, frames)
        _write(mpath, {"video_id": vid, "video_path": str(video_path), **info})
        log.info("[%s] %d keyframes from %.1fs video", vid, len(frames), info.get("duration", 0))
    else:
        log.debug("[%s] keyframes cached", vid)
    frames = _read(fpath)

    # 4. captions (only for frames that do not have one yet)
    if do_captions and cfg["caption"]["backend"] != "none":
        captioner = get_captioner(cfg)
        changed = False
        to_caption = [fr for fr in frames if force or not fr.get("caption")]
        if to_caption:
            log.info("[%s] captioning %d frames ...", vid, len(to_caption))
        for fr in to_caption:
            fr["caption"] = captioner.caption(out / fr["path"])
            changed = True
        if changed:
            _write(fpath, frames)
            log.info("[%s] captioning complete", vid)
    return out
