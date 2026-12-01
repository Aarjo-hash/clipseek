"""Compare experiment runs and generate analysis for the experiment log.

Reads the JSON files from experiments/ and produces:
- A side-by-side table of all runs
- Per-signal ablation deltas (what did each signal add?)
- Best config per question type
"""
from __future__ import annotations

import json
from pathlib import Path


def load_runs(experiments_dir: Path) -> list[dict]:
    """Load all experiment JSONs, sorted by filename (timestamp)."""
    runs = []
    for p in sorted(experiments_dir.glob("*.json")):
        if p.name == "results.csv":
            continue
        data = json.loads(p.read_text())
        data["_run_id"] = p.stem
        runs.append(data)
    return runs


def compare_table(runs: list[dict], metric: str = "mrr") -> str:
    """Side-by-side table comparing the same ablation configs across runs."""
    if not runs:
        return "No experiment runs found."

    # Gather all config names across runs
    all_configs = []
    for run in runs:
        for name in run["results"]:
            if name not in all_configs:
                all_configs.append(name)

    lines = []
    header = f"| config | " + " | ".join(r["_run_id"][:15] for r in runs) + " |"
    sep = "|---|" + "---|" * len(runs)
    lines.extend([header, sep])

    for config in all_configs:
        vals = []
        for run in runs:
            r = run["results"].get(config)
            if r is None:
                vals.append("-")
            elif metric == "mrr":
                vals.append(f"{r['mrr']:.3f}")
            elif metric.startswith("recall@"):
                k = int(metric.split("@")[1])
                vals.append(f"{r['recall'].get(str(k), r['recall'].get(k, '-')):.3f}")
            else:
                vals.append("-")
        lines.append(f"| {config} | " + " | ".join(vals) + " |")

    return "\n".join(lines)


def ablation_deltas(run: dict) -> str:
    """Show what each signal added over the baselines within one run.

    Compares: bm25 → text-hybrid (adds dense), text-hybrid → fused (adds caption+visual),
    fused → fused+rerank (adds reranker).
    """
    r = run["results"]
    lines = ["### Ablation deltas\n"]

    pairs = [
        ("bm25", "text-hybrid", "adding dense embeddings"),
        ("text-hybrid", "fused", "adding caption + visual signals"),
        ("fused", "fused+rerank", "adding cross-encoder reranker"),
        ("bm25", "dense", "dense alone vs bm25 alone"),
        ("dense", "caption-only", "captions alone vs dense alone"),
    ]

    for base_name, improved_name, description in pairs:
        base = r.get(base_name)
        improved = r.get(improved_name)
        if base is None or improved is None:
            continue
        delta_mrr = improved["mrr"] - base["mrr"]
        sign = "+" if delta_mrr >= 0 else ""
        lines.append(f"- **{base_name} → {improved_name}** ({description}): "
                      f"MRR {sign}{delta_mrr:.3f}")

        # Per-type breakdown
        for t in sorted(set(list(base.get("by_type", {})) + list(improved.get("by_type", {})))):
            bt_base = base.get("by_type", {}).get(t)
            bt_imp = improved.get("by_type", {}).get(t)
            if bt_base and bt_imp and bt_base["n"] > 0:
                d = bt_imp["mrr"] - bt_base["mrr"]
                s = "+" if d >= 0 else ""
                lines.append(f"  - {t}: MRR {s}{d:.3f}")

    return "\n".join(lines)


def best_per_type(run: dict) -> str:
    """Which config is best for each question type?"""
    r = run["results"]
    types: set[str] = set()
    for res in r.values():
        types.update(res.get("by_type", {}).keys())

    lines = ["### Best config per question type\n"]
    for t in sorted(types):
        best_name, best_mrr = None, -1
        for name, res in r.items():
            bt = res.get("by_type", {}).get(t)
            if bt and bt["mrr"] > best_mrr:
                best_mrr = bt["mrr"]
                best_name = name
        if best_name:
            lines.append(f"- **{t}**: {best_name} (MRR {best_mrr:.3f})")

    return "\n".join(lines)


def full_analysis(experiments_dir: Path) -> str:
    """Generate a full analysis report from the latest run."""
    runs = load_runs(experiments_dir)
    if not runs:
        return "No experiment runs found in " + str(experiments_dir)

    parts = [
        f"## Experiment analysis ({len(runs)} run{'s' if len(runs) != 1 else ''})\n",
    ]

    # Latest run analysis
    latest = runs[-1]
    parts.append(f"### Latest run: {latest['_run_id']}\n")
    parts.append(f"Questions: {latest['n_questions']}\n")

    # Results table
    ks = sorted(set(int(k) for r in latest["results"].values() for k in r.get("recall", {})))
    if ks:
        head = "| config | " + " | ".join(f"R@{k}" for k in ks) + " | MRR | ms/q |"
        sep = "|---|" + "---|" * (len(ks) + 2)
        parts.extend([head, sep])
        for name, res in latest["results"].items():
            cells = " | ".join(f"{res['recall'].get(str(k), res['recall'].get(k, 0)):.3f}" for k in ks)
            ms = res.get("ms_per_query", "-")
            parts.append(f"| {name} | {cells} | {res['mrr']:.3f} | {ms} |")

    parts.append("")
    parts.append(ablation_deltas(latest))
    parts.append("")
    parts.append(best_per_type(latest))

    # Cross-run comparison if >1 run
    if len(runs) > 1:
        parts.append("")
        parts.append("### Cross-run MRR comparison\n")
        parts.append(compare_table(runs))

    return "\n".join(parts)
