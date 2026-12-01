"""Command line entry point: ingest, index, search, eval, transcript."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from clipseek.config import load_config, path_of
from clipseek.log import setup_logging
from clipseek.schema import fmt_ts


def _handle_import(exc: ImportError) -> int:
    """Print a clear message when an optional dependency is missing."""
    print(f"\n✗ {exc}", file=sys.stderr)
    print("  Install the missing extra, e.g.:  pip install -e '.[all]'", file=sys.stderr)
    return 1


def cmd_download(args, cfg) -> int:
    """Download videos from URLs (YouTube, Vimeo, etc.) into the videos directory."""
    import re
    import shutil
    import subprocess

    ytdlp = shutil.which("yt-dlp") or shutil.which("youtube-dl")
    if not ytdlp:
        print("✗ yt-dlp not found. Install it:", file=sys.stderr)
        print("  pip install yt-dlp", file=sys.stderr)
        return 1

    videos_dir = path_of(cfg, "videos_dir")
    videos_dir.mkdir(parents=True, exist_ok=True)

    downloaded = []
    for url in args.urls:
        # Derive a filename: use --name if given (single URL), else let yt-dlp pick
        if args.name and len(args.urls) == 1:
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", args.name).strip("_")
        else:
            name = "%(title)s"
        out_template = str(videos_dir / f"{name}.%(ext)s")

        print(f"↓ Downloading: {url}")
        cmd = [
            ytdlp,
            "-f", "bestvideo[height<=720]+bestaudio/best[height<=720]",
            "--merge-output-format", "mp4",
            "-o", out_template,
            "--no-playlist",
            "--no-overwrites",
            "--print", "after_move:filepath",
            url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ✗ Failed: {result.stderr.strip()[:200]}", file=sys.stderr)
            continue

        # yt-dlp --print after_move:filepath gives us the final path
        saved = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else None
        if saved and Path(saved).exists():
            size_mb = Path(saved).stat().st_size / 1e6
            print(f"  ✓ Saved: {Path(saved).name} ({size_mb:.1f} MB)")
            downloaded.append(saved)
        else:
            # Fallback: find the most recently created file
            candidates = sorted(videos_dir.glob("*.mp4"), key=lambda f: f.stat().st_mtime, reverse=True)
            if candidates:
                size_mb = candidates[0].stat().st_size / 1e6
                print(f"  ✓ Saved: {candidates[0].name} ({size_mb:.1f} MB)")
                downloaded.append(str(candidates[0]))
            else:
                print(f"  ✗ Download may have succeeded but file not found", file=sys.stderr)

    print(f"\n{len(downloaded)}/{len(args.urls)} downloaded to {videos_dir}/")
    if downloaded and args.ingest:
        print("\nAuto-ingesting downloaded videos ...")
        from clipseek.ingest.pipeline import ingest_video
        for i, vpath in enumerate(downloaded, 1):
            print(f"[{i}/{len(downloaded)}] ingesting {Path(vpath).name} ...")
            try:
                out = ingest_video(vpath, cfg, force=False, do_captions=not args.no_captions)
            except ImportError as exc:
                return _handle_import(exc)
            print(f"  -> {out}")
    elif downloaded:
        print(f"\nNext: clipseek ingest {videos_dir}/")
    return 0 if downloaded else 1


def cmd_ingest(args, cfg) -> int:
    from clipseek.ingest.pipeline import find_videos, ingest_video

    videos = [v for p in args.paths for v in find_videos(p)]
    if not videos:
        print("No videos found.", file=sys.stderr)
        return 1
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] ingesting {v.name} ...")
        try:
            out = ingest_video(v, cfg, force=args.force, do_captions=not args.no_captions)
        except ImportError as exc:
            return _handle_import(exc)
        print(f"  -> {out}")
    return 0


def cmd_index(args, cfg) -> int:
    from clipseek.index.build import build_index
    from clipseek.index.embedders import get_image_embedder, get_text_embedder

    try:
        text_emb = get_text_embedder(cfg)
        image = None if args.no_visual else get_image_embedder(cfg)
    except ImportError as exc:
        return _handle_import(exc)
    b = build_index(cfg, text_emb, image)
    print(f"indexed {len(b.chunks)} chunks, {len(b.frames)} frames from {len(b.videos)} videos")
    print("signals:", ", ".join(n for n in ("dense", "caption", "visual") if getattr(b, n) is not None), "+ bm25")
    return 0


def cmd_search(args, cfg) -> int:
    from clipseek.app.factory import make_retriever

    try:
        r = make_retriever(cfg, with_reranker=args.rerank)
    except ImportError as exc:
        return _handle_import(exc)
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    for i, h in enumerate(r.search_mode(args.query, args.mode, args.k, args.rerank), start=1):
        print(f"{i}. {h.video_id} {fmt_ts(h.start)}-{fmt_ts(h.end)}  score={h.score:.4f}")
        if h.text:
            print("   " + h.text[:200].replace("\n", " "))
        for c in h.captions[:1]:
            print("   [screen] " + c[:160].replace("\n", " "))
    return 0


def cmd_eval(args, cfg) -> int:
    from clipseek.app.factory import make_retriever
    from clipseek.eval.run_eval import load_questions, run_ablations, save_run, to_markdown

    qpath = Path(args.questions) if args.questions else path_of(cfg, "eval_questions")
    questions = load_questions(qpath)
    needs_rerank = any(a.get("rerank") for a in cfg["eval"]["ablations"])
    retriever = make_retriever(cfg, with_reranker=needs_rerank)
    results = run_ablations(retriever, questions, cfg)
    print(to_markdown(results, tuple(cfg["eval"]["ks"])))
    print(f"\nsaved: {save_run(cfg, results, len(questions))}")
    return 0


def cmd_transcript(args, cfg) -> int:
    """Print a transcript with timestamps. Handy when writing ground-truth answers."""
    p = path_of(cfg, "processed_dir") / args.video_id / "transcript.json"
    if not p.exists():
        print(f"No transcript at {p}", file=sys.stderr)
        return 1
    for s in json.loads(p.read_text()):
        print(f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] {s['text']}")
    return 0


def cmd_compare(args, cfg) -> int:
    """Compare experiment runs and print analysis."""
    from clipseek.eval.compare import full_analysis

    exp_dir = path_of(cfg, "experiments_dir")
    print(full_analysis(exp_dir))
    return 0


def cmd_stats(args, cfg) -> int:
    """Show statistics about the processed corpus."""
    processed = path_of(cfg, "processed_dir")
    if not processed.exists():
        print("No processed data. Run `clipseek ingest` first.", file=sys.stderr)
        return 1
    total_chunks, total_frames, total_duration = 0, 0, 0.0
    videos = []
    for d in sorted(p for p in processed.iterdir() if p.is_dir()):
        chunks_path = d / "chunks.json"
        if not chunks_path.exists():
            continue
        chunks = json.loads(chunks_path.read_text())
        frames = json.loads((d / "frames.json").read_text()) if (d / "frames.json").exists() else []
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        dur = meta.get("duration", 0)
        n_captioned = sum(1 for f in frames if f.get("caption"))
        videos.append({
            "id": d.name, "chunks": len(chunks), "frames": len(frames),
            "captioned": n_captioned, "duration": dur,
        })
        total_chunks += len(chunks)
        total_frames += len(frames)
        total_duration += dur

    print(f"Corpus: {len(videos)} video(s), {total_duration/60:.1f} min total\n")
    print(f"{'video':30s} {'chunks':>7s} {'frames':>7s} {'captioned':>10s} {'duration':>10s}")
    print("─" * 70)
    for v in videos:
        print(f"{v['id']:30s} {v['chunks']:7d} {v['frames']:7d} "
              f"{v['captioned']:10d} {v['duration']/60:9.1f}m")
    print("─" * 70)
    print(f"{'TOTAL':30s} {total_chunks:7d} {total_frames:7d} "
          f"{'':>10s} {total_duration/60:9.1f}m")

    # Index stats
    idx_dir = path_of(cfg, "index_dir")
    if (idx_dir / "chunks.json").exists():
        idx_chunks = json.loads((idx_dir / "chunks.json").read_text())
        visual_only = sum(1 for c in idx_chunks if c.get("visual_only"))
        signals = []
        for name in ("dense", "caption", "visual"):
            if (idx_dir / f"{name}.npy").exists():
                signals.append(name)
        signals.append("bm25")
        print(f"\nIndex: {len(idx_chunks)} chunks ({visual_only} visual-only), "
              f"signals: {', '.join(signals)}")

    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="clipseek", description=__doc__)
    ap.add_argument("--config", help="YAML file merged over configs/default.yaml")
    ap.add_argument("--verbose", "-v", action="store_true", help="DEBUG-level logging")
    ap.add_argument("--quiet", "-q", action="store_true", help="suppress log output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download videos from YouTube/Vimeo/etc. URLs")
    p.add_argument("urls", nargs="+", help="video URLs to download")
    p.add_argument("--name", help="filename stem for the download (single URL only)")
    p.add_argument("--ingest", action="store_true", help="auto-ingest after downloading")
    p.add_argument("--no-captions", action="store_true", help="skip captioning during auto-ingest")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("ingest", help="transcribe, keyframe and caption videos")
    p.add_argument("paths", nargs="+")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-captions", action="store_true")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("index", help="build search indexes from processed videos")
    p.add_argument("--no-visual", action="store_true", help="skip SigLIP frame embeddings")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("search", help="search from the terminal")
    p.add_argument("query")
    p.add_argument("--mode", default="fused")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--rerank", action="store_true")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("eval", help="run all ablations over the question set")
    p.add_argument("--questions")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("transcript", help="print a transcript with timestamps")
    p.add_argument("video_id")
    p.set_defaults(fn=cmd_transcript)

    p = sub.add_parser("compare", help="compare experiment runs and show analysis")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("stats", help="show corpus and index statistics")
    p.set_defaults(fn=cmd_stats)

    args = ap.parse_args(argv)
    level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=level, quiet=args.quiet)
    return args.fn(args, load_config(args.config))


if __name__ == "__main__":
    raise SystemExit(main())
