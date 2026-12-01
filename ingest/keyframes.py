"""Pick frames worth indexing: one whenever the picture changes, plus a heartbeat."""
from __future__ import annotations

from pathlib import Path


def should_keep(
    dist: float | None,
    t: float,
    last_t: float | None,
    diff_threshold: float,
    min_gap_s: float,
    max_gap_s: float,
) -> bool:
    """Decision rule, kept separate from OpenCV so it can be unit tested.

    dist is the histogram distance to the last kept frame (None before the first).
    """
    if last_t is None or dist is None:
        return True
    gap = t - last_t
    if gap >= max_gap_s:
        return True
    return gap >= min_gap_s and dist > diff_threshold


def extract_keyframes(
    video_path: str,
    out_dir: Path,
    sample_every_s: float = 1.0,
    diff_threshold: float = 0.30,
    min_gap_s: float = 3.0,
    max_gap_s: float = 30.0,
    max_side_px: int = 768,
) -> tuple[list[dict], dict]:
    """Return ([{frame_id, t, path}], {duration, fps}). Paths are relative to out_dir."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("Install the vision extra: pip install -e '.[vision]'") from exc

    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * sample_every_s)))

    kept: list[dict] = []
    last_hist = None
    last_t: float | None = None
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                t = i / fps
                small = cv2.resize(frame, (160, 90))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                dist = (
                    None
                    if last_hist is None
                    else float(cv2.compareHist(last_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                )
                if should_keep(dist, t, last_t, diff_threshold, min_gap_s, max_gap_s):
                    h, w = frame.shape[:2]
                    scale = max_side_px / max(h, w)
                    if scale < 1:
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    name = f"{int(t * 1000):08d}.jpg"
                    cv2.imwrite(str(frames_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    kept.append({"frame_id": len(kept), "t": round(t, 2), "path": f"frames/{name}"})
                    last_hist, last_t = hist, t
        i += 1
    cap.release()

    duration = (n_frames or i) / fps
    return kept, {"duration": round(duration, 2), "fps": round(fps, 3)}
