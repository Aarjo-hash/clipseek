"""A tiny cosine-similarity vector store. Exact search is fast enough for tens of hours of video."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, vecs: np.ndarray | None = None, ids: list[int] | None = None):
        self.vecs = np.zeros((0, 0), dtype=np.float32) if vecs is None else vecs.astype(np.float32)
        self.ids: list[int] = list(ids or [])
        if len(self.ids) != len(self.vecs):
            raise ValueError("ids and vecs must have the same length")

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, qvec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        """Return [(id, cosine)] best first. Vectors are expected to be L2-normalised."""
        if not len(self):
            return []
        scores = self.vecs @ qvec.astype(np.float32).reshape(-1)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.ids[i], float(scores[i])) for i in top]

    def save(self, directory: Path, name: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / f"{name}.npy", self.vecs)
        (directory / f"{name}.ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(cls, directory: Path, name: str) -> "VectorStore | None":
        vp, ip = directory / f"{name}.npy", directory / f"{name}.ids.json"
        if not (vp.exists() and ip.exists()):
            return None
        return cls(np.load(vp), json.loads(ip.read_text()))
