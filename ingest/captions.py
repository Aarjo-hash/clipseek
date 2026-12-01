"""Describe keyframes in words so slides, diagrams and on-screen text become searchable."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Protocol

CAPTION_PROMPT = (
    "You are indexing a video frame for search. In 2-3 sentences describe what is shown "
    "(slide, diagram, whiteboard, demo, person, scene). Transcribe any visible text or "
    "equation verbatim and name any diagram type. Do not guess beyond what is visible."
)


class Captioner(Protocol):
    def caption(self, image_path: Path) -> str: ...


class NullCaptioner:
    def caption(self, image_path: Path) -> str:
        return ""


class AnthropicCaptioner:
    def __init__(self, model: str, max_tokens: int = 250):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError("Install the LLM extra: pip install -e '.[llm]'") from exc
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.max_tokens = max_tokens

    def caption(self, image_path: Path) -> str:
        data = base64.standard_b64encode(Path(image_path).read_bytes()).decode()
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                        },
                        {"type": "text", "text": CAPTION_PROMPT},
                    ],
                }
            ],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


class Florence2Captioner:
    """Free local captioning using Microsoft Florence-2 (~0.8 GB).

    Generates a detailed description + OCR of each frame with no API cost.
    Install: pip install transformers torch pillow
    """

    def __init__(self, model: str = "microsoft/Florence-2-base", device: str = "auto"):
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Install the vision extra: pip install -e '.[vision]'"
            ) from exc

        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, trust_remote_code=True
        ).to(device)

    def caption(self, image_path: Path) -> str:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        parts = []

        # Detailed caption
        for task in ("<MORE_DETAILED_CAPTION>", "<OCR>"):
            inputs = self.processor(text=task, images=image, return_tensors="pt").to(self.device)
            generated = self.model.generate(
                **inputs, max_new_tokens=200, num_beams=3, early_stopping=True
            )
            text = self.processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(text, task=task, image_size=image.size)
            result = parsed.get(task, "").strip()
            if result:
                parts.append(result)

        return " ".join(parts)


class BLIPCaptioner:
    """Free local captioning using BLIP-2 (~3.5 GB).

    Higher quality than Florence-2 but needs more RAM.
    Install: pip install transformers torch pillow accelerate
    """

    def __init__(self, model: str = "Salesforce/blip2-opt-2.7b", device: str = "auto"):
        try:
            from transformers import Blip2ForConditionalGeneration, Blip2Processor
        except ImportError as exc:
            raise ImportError(
                "Install the vision extra: pip install -e '.[vision]' accelerate"
            ) from exc

        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.processor = Blip2Processor.from_pretrained(model)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model, torch_dtype=dtype
        ).to(device)

    def caption(self, image_path: Path) -> str:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, text=CAPTION_PROMPT, return_tensors="pt").to(self.device)
        generated = self.model.generate(**inputs, max_new_tokens=200)
        return self.processor.decode(generated[0], skip_special_tokens=True).strip()


def get_captioner(cfg) -> Captioner:
    backend = cfg["caption"]["backend"]
    if backend == "none":
        return NullCaptioner()
    if backend == "anthropic":
        return AnthropicCaptioner(cfg["caption"]["model"], cfg["caption"].get("max_tokens", 250))
    if backend == "florence2":
        model = cfg["caption"].get("model", "microsoft/Florence-2-base")
        device = cfg["caption"].get("device", "auto")
        return Florence2Captioner(model=model, device=device)
    if backend == "blip2":
        model = cfg["caption"].get("model", "Salesforce/blip2-opt-2.7b")
        device = cfg["caption"].get("device", "auto")
        return BLIPCaptioner(model=model, device=device)
    raise ValueError(f"Unknown caption backend: {backend}. Options: none, anthropic, florence2, blip2")
