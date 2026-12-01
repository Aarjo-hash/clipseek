"""A small BM25 so keyword search works with no extra dependencies."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(c.values()) for c in tfs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 0.0

        df: Counter = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(tfs):
            df.update(c.keys())
            for term, freq in c.items():
                self.postings[term].append((i, freq))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc, freq in self.postings[term]:
                norm = 1 - self.b + self.b * self.lens[doc] / (self.avg_len or 1.0)
                scores[doc] += idf * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
