"""Lightweight performance tracking across the pipeline.

Records wall-clock times, token counts, and frame/chunk throughput so the
experiment log and README can report real numbers.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PerfRecord:
    """One tracked operation."""
    name: str
    wall_s: float = 0.0
    items: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def items_per_s(self) -> float:
        return self.items / self.wall_s if self.wall_s > 0 else 0.0


class PerfTracker:
    """Accumulates performance data for one pipeline run.

    Usage:
        tracker = PerfTracker()
        with tracker.track("transcribe", items=1):
            transcribe(...)
        tracker.record("embed_text", wall_s=0.5, items=200)
        tracker.save(path)
    """

    def __init__(self):
        self.records: list[PerfRecord] = []
        self._api_tokens: dict[str, int] = {"input": 0, "output": 0}

    @contextmanager
    def track(self, name: str, items: int = 0, **details):
        """Context manager that times a block."""
        t0 = time.perf_counter()
        yield
        wall = time.perf_counter() - t0
        self.records.append(PerfRecord(name, wall, items, details))

    def record(self, name: str, wall_s: float, items: int = 0, **details):
        """Add a record from an already-measured operation."""
        self.records.append(PerfRecord(name, wall_s, items, details))

    def add_api_tokens(self, input_tokens: int, output_tokens: int):
        """Track Anthropic API token usage."""
        self._api_tokens["input"] += input_tokens
        self._api_tokens["output"] += output_tokens

    def total_wall_s(self) -> float:
        return sum(r.wall_s for r in self.records)

    def summary(self) -> dict:
        """Return a summary dict for logging."""
        by_stage: dict[str, dict] = {}
        for r in self.records:
            if r.name not in by_stage:
                by_stage[r.name] = {"wall_s": 0.0, "items": 0, "calls": 0}
            by_stage[r.name]["wall_s"] += r.wall_s
            by_stage[r.name]["items"] += r.items
            by_stage[r.name]["calls"] += 1

        for name, s in by_stage.items():
            s["wall_s"] = round(s["wall_s"], 3)
            if s["items"] > 0 and s["wall_s"] > 0:
                s["items_per_s"] = round(s["items"] / s["wall_s"], 1)

        return {
            "total_wall_s": round(self.total_wall_s(), 3),
            "api_tokens": dict(self._api_tokens) if any(self._api_tokens.values()) else None,
            "stages": by_stage,
        }

    def save(self, path: Path):
        """Append the summary to a JSONL perf log."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **self.summary()}) + "\n")

    def print_summary(self):
        """Pretty-print the performance summary."""
        s = self.summary()
        print(f"\n{'─' * 50}")
        print(f"Performance summary  (total: {s['total_wall_s']:.1f}s)")
        print(f"{'─' * 50}")
        for name, stage in s["stages"].items():
            line = f"  {name:25s} {stage['wall_s']:7.1f}s"
            if stage.get("items_per_s"):
                line += f"  ({stage['items_per_s']:.0f} items/s)"
            elif stage["items"]:
                line += f"  ({stage['items']} items)"
            print(line)
        if s["api_tokens"]:
            inp, out = s["api_tokens"]["input"], s["api_tokens"]["output"]
            # Rough cost estimate (Haiku pricing as of 2025)
            cost = inp * 0.25 / 1e6 + out * 1.25 / 1e6
            print(f"\n  API tokens: {inp:,} in / {out:,} out  (~${cost:.3f})")
        print(f"{'─' * 50}")
