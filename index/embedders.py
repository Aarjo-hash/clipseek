"""Embedding backends. Heavy models are imported lazily so the rest of the code stays light."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from clipseek.index.bm25 import tokenize


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


class HashingEmbedder:
    """Deterministic bag-of-words hashing. No model, no download. Used in tests and as a smoke baseline."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                h = zlib.crc32(tok.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return _l2(out)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)


class SentenceTransformerEmbedder:
    def __init__(self, model: str, query_prefix: str = "", doc_prefix: str = "", batch_size: int = 64):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError("Install the text extra: pip install -e '.[text]'") from exc
        self.model = SentenceTransformer(model)
        self.qp, self.dp, self.bs = query_prefix, doc_prefix, batch_size

    def _enc(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.bs, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return self._enc([self.dp + t for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._enc([self.qp + t for t in texts])


class SigLIPEmbedder:
    """Image and text towers share one space, so a text query can retrieve frames directly."""

    def __init__(self, model: str, batch_size: int = 32, device: str | None = None):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError("Install the vision extra: pip install -e '.[vision]'") from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model)
        self.bs = batch_size

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        from PIL import Image

        out = []
        with self.torch.no_grad():
            for i in range(0, len(paths), self.bs):
                imgs = [Image.open(p).convert("RGB") for p in paths[i : i + self.bs]]
                inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
                out.append(self.model.get_image_features(**inputs).cpu().numpy())
        return _l2(np.concatenate(out)).astype(np.float32) if out else np.zeros((0, 0), np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.bs):
                inputs = self.processor(
                    text=texts[i : i + self.bs], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt",
                ).to(self.device)
                out.append(self.model.get_text_features(**inputs).cpu().numpy())
        return _l2(np.concatenate(out)).astype(np.float32)


def get_text_embedder(cfg):
    t = cfg["embeddings"]["text"]
    if t["backend"] == "hashing":
        return HashingEmbedder()
    if t["backend"] == "sentence-transformers":
        return SentenceTransformerEmbedder(
            t["model"], t.get("query_prefix", ""), t.get("doc_prefix", ""), t.get("batch_size", 64)
        )
    raise ValueError(f"Unknown text embedder: {t['backend']}")


def get_image_embedder(cfg):
    i = cfg["embeddings"]["image"]
    if i["backend"] == "none":
        return None
    if i["backend"] == "siglip":
        return SigLIPEmbedder(i["model"], i.get("batch_size", 32))
    raise ValueError(f"Unknown image embedder: {i['backend']}")
