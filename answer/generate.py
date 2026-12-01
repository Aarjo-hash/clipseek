"""Grounded answers with timestamp citations, and an explicit way to say 'not found'."""
from __future__ import annotations

import base64
from pathlib import Path

from clipseek.log import get_logger
from clipseek.schema import Hit, fmt_ts

log = get_logger(__name__)

SYSTEM = (
    "You answer questions about videos using only the evidence provided: transcript excerpts "
    "and descriptions or images of frames, each tagged with a video id and time range. "
    "Cite every claim like [video_id @ mm:ss]. If the evidence does not contain the answer, "
    "reply exactly 'INSUFFICIENT EVIDENCE' followed by one sentence on what is missing. "
    "Never use outside knowledge to fill gaps."
)

ABSTAIN_PREFIX = "INSUFFICIENT EVIDENCE"


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        lines = [f"[{i}] {h.video_id} {fmt_ts(h.start)}-{fmt_ts(h.end)}"]
        if h.text:
            lines.append(f"Speech: {h.text}")
        for c in h.captions:
            lines.append(f"On screen: {c}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _usable(hits: list[Hit]) -> bool:
    return any(h.text.strip() or h.captions or h.frame_paths for h in hits)


def _answer_anthropic(question: str, hits: list[Hit], cfg, client=None) -> dict:
    """Answer via Anthropic API (paid)."""
    citations = [
        {"video_id": h.video_id, "start": h.start, "end": h.end, "ts": fmt_ts(h.start)} for h in hits
    ]
    if client is None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install the LLM extra: pip install -e '.[llm]'") from exc
        client = anthropic.Anthropic()

    a = cfg["answer"]
    content: list[dict] = []
    n_frames = int(a.get("include_frames", 0))
    if n_frames:
        for h in hits:
            for p in h.frame_paths[:n_frames]:
                if Path(p).exists():
                    data = base64.standard_b64encode(Path(p).read_bytes()).decode()
                    content.append({"type": "text", "text": f"Frame from {h.video_id} near {fmt_ts(h.start)}:"})
                    content.append({"type": "image", "source": {"type": "base64",
                                                                "media_type": "image/jpeg", "data": data}})
    content.append({"type": "text", "text": f"Evidence:\n{build_context(hits)}\n\nQuestion: {question}"})

    msg = client.messages.create(
        model=a["model"], max_tokens=a.get("max_tokens", 600), system=SYSTEM,
        messages=[{"role": "user", "content": content}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    abstained = text.upper().startswith(ABSTAIN_PREFIX)
    usage_obj = getattr(msg, "usage", None)
    tokens_in = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
    tokens_out = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
    log.info("answer (anthropic): %d tokens in, %d out, abstained=%s", tokens_in, tokens_out, abstained)
    return {"answer": text, "abstained": abstained, "citations": [] if abstained else citations,
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out}}


def _answer_ollama(question: str, hits: list[Hit], cfg) -> dict:
    """Answer via local Ollama (free, no API key needed).

    Requires Ollama running locally: https://ollama.com
    Start with: ollama run <model>  (e.g. ollama run llama3.1)
    """
    import json
    import urllib.request
    import urllib.error

    citations = [
        {"video_id": h.video_id, "start": h.start, "end": h.end, "ts": fmt_ts(h.start)} for h in hits
    ]
    a = cfg["answer"]
    model = a.get("model", "llama3.1")
    base_url = a.get("ollama_url", "http://localhost:11434")
    max_tokens = a.get("max_tokens", 600)

    # Build text-only prompt (Ollama text models don't take images)
    context = build_context(hits)
    prompt = f"{SYSTEM}\n\nEvidence:\n{context}\n\nQuestion: {question}"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_predict": max_tokens},
    }).encode()

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode())
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Cannot reach Ollama at {base_url}. "
            "Install from https://ollama.com and run: ollama run " + model
        ) from exc

    text = result.get("message", {}).get("content", "").strip()
    abstained = text.upper().startswith(ABSTAIN_PREFIX)

    tokens_in = result.get("prompt_eval_count", 0)
    tokens_out = result.get("eval_count", 0)
    log.info("answer (ollama/%s): %d tokens in, %d out, abstained=%s", model, tokens_in, tokens_out, abstained)

    return {"answer": text, "abstained": abstained, "citations": [] if abstained else citations,
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out}}


def _answer_transformers(question: str, hits: list[Hit], cfg) -> dict:
    """Answer via local HuggingFace transformers pipeline (free, no server needed).

    Uses a small instruction-tuned model that runs on CPU.
    Install: pip install transformers torch accelerate
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "Install transformers: pip install transformers torch accelerate"
        ) from exc

    a = cfg["answer"]
    model = a.get("model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    max_tokens = a.get("max_tokens", 600)

    citations = [
        {"video_id": h.video_id, "start": h.start, "end": h.end, "ts": fmt_ts(h.start)} for h in hits
    ]

    context = build_context(hits)
    prompt = f"{SYSTEM}\n\nEvidence:\n{context}\n\nQuestion: {question}"

    pipe = pipeline("text-generation", model=model, device_map="auto", max_new_tokens=max_tokens)
    messages = [{"role": "user", "content": prompt}]
    result = pipe(messages, max_new_tokens=max_tokens)
    text = result[0]["generated_text"]
    # pipeline returns the full conversation; extract assistant reply
    if isinstance(text, list):
        text = text[-1].get("content", "") if text else ""
    text = text.strip()

    abstained = text.upper().startswith(ABSTAIN_PREFIX)
    log.info("answer (transformers/%s): abstained=%s", model, abstained)

    return {"answer": text, "abstained": abstained, "citations": [] if abstained else citations,
            "usage": {"input_tokens": 0, "output_tokens": 0}}


def answer_question(question: str, hits: list[Hit], cfg, client=None) -> dict:
    """Return {answer, abstained, citations}.

    Abstains without calling any model if there is no evidence.
    Backend is selected by cfg['answer']['backend']:
      - 'anthropic' (default): uses Claude API (requires ANTHROPIC_API_KEY)
      - 'ollama': uses local Ollama server (free, no API key)
      - 'transformers': uses local HuggingFace model (free, no server)
    """
    if not hits or not _usable(hits):
        log.info("abstaining — no usable evidence for: %s", question[:80])
        return {"answer": f"{ABSTAIN_PREFIX}. Nothing relevant was retrieved.", "abstained": True,
                "citations": []}

    backend = cfg["answer"].get("backend", "anthropic")

    if backend == "ollama":
        return _answer_ollama(question, hits, cfg)
    if backend == "transformers":
        return _answer_transformers(question, hits, cfg)
    # default: anthropic
    return _answer_anthropic(question, hits, cfg, client=client)
