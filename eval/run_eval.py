"""Run every ablation in the config over the question set and write a results table."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from clipseek.config import Cfg, path_of
from clipseek.eval.metrics import evaluate

QUESTION_TYPES = {"spoken", "visual", "mixed"}


def load_questions(path: Path) -> list[dict]:
    qs: list[dict] = []
    for ln, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        q = json.loads(line)
        for key in ("id", "question", "answers"):
            if key not in q:
                raise ValueError(f"{path}:{ln} missing '{key}'")
        if q.get("type") not in QUESTION_TYPES:
            raise ValueError(f"{path}:{ln} type must be one of {sorted(QUESTION_TYPES)}")
        qs.append(q)
    ids = [q["id"] for q in qs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return qs


def run_ablations(retriever, questions: list[dict], cfg: Cfg) -> dict:
    ks = tuple(cfg["eval"]["ks"])
    tol = float(cfg["eval"]["tolerance_s"])
    top_k = max(ks)
    results: dict[str, dict] = {}
    for ab in cfg["eval"]["ablations"]:
        t0 = time.perf_counter()
        ranked = {
            q["id"]: [
                h.span()
                for h in retriever.search(q["question"], ab["signals"], top_k, ab.get("rerank", False))
            ]
            for q in questions
        }
        res = evaluate(questions, ranked, ks, tol)
        res["signals"] = list(ab["signals"])
        res["rerank"] = bool(ab.get("rerank", False))
        res["skipped_signals"] = list(retriever.last_skipped)
        res["ms_per_query"] = round(1000 * (time.perf_counter() - t0) / max(1, len(questions)), 1)
        results[ab["name"]] = res
    return results


def to_markdown(results: dict, ks: tuple[int, ...]) -> str:
    head = "| config | " + " | ".join(f"R@{k}" for k in ks) + " | MRR | ms/q |"
    sep = "|---|" + "---|" * (len(ks) + 2)
    rows = [head, sep]
    for name, r in results.items():
        cells = " | ".join(f"{r['recall'][k]:.3f}" for k in ks)
        rows.append(f"| {name} | {cells} | {r['mrr']:.3f} | {r['ms_per_query']} |")
    types = sorted({t for r in results.values() for t in r["by_type"]})
    for t in types:
        rows += ["", f"**{t} questions**", "", head, sep]
        for name, r in results.items():
            bt = r["by_type"].get(t)
            if not bt or not bt["n"]:
                continue
            cells = " | ".join(f"{bt['recall'][k]:.3f}" for k in ks)
            rows.append(f"| {name} | {cells} | {bt['mrr']:.3f} | |")
    return "\n".join(rows)


def save_run(cfg: Cfg, results: dict, n_questions: int) -> Path:
    out_dir = path_of(cfg, "experiments_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}.json"
    path.write_text(json.dumps({"n_questions": n_questions, "results": results}, indent=2))

    ks = tuple(cfg["eval"]["ks"])
    csv_path = out_dir / "results.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "config", "n", *[f"recall@{k}" for k in ks], "mrr", "ms_per_query"])
        for name, r in results.items():
            w.writerow([stamp, name, r["n"], *[f"{r['recall'][k]:.4f}" for k in ks],
                        f"{r['mrr']:.4f}", r["ms_per_query"]])
    return path
