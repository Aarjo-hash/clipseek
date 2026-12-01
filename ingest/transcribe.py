"""Speech to timestamped text with faster-whisper."""
from __future__ import annotations

from clipseek.schema import Segment


def transcribe(
    video_path: str,
    model_size: str = "small",
    device: str = "auto",
    compute_type: str = "int8",
    language: str | None = None,
    vad_filter: bool = True,
) -> list[Segment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("Install the ASR extra: pip install -e '.[asr]'") from exc

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    raw, _info = model.transcribe(video_path, language=language, vad_filter=vad_filter)
    return [
        Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
        for s in raw
        if s.text and s.text.strip()
    ]
