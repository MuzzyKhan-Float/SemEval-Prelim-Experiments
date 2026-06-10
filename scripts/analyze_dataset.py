"""Quick exploratory data analysis on the AER dataset.

Run:
    python scripts/analyze_dataset.py --split dev

Outputs a small JSON summary to results/analysis/<split>.json and prints to stdout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # add project root to sys.path

from src.utils.data_loader import DEFAULT_DATA_ROOT, load_split


def _stats(xs: list[int]) -> dict:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "min": min(xs),
        "max": max(xs),
        "mean": round(statistics.mean(xs), 2),
        "median": int(statistics.median(xs)),
        "stdev": round(statistics.pstdev(xs), 2),
    }


def analyze(split: str, data_root: str) -> dict:
    exs = load_split(split, data_root)
    n = len(exs)

    n_docs = [len(e.docs) for e in exs]
    evidence_chars = [sum(len(d.text()) for d in e.docs) for e in exs]
    target_chars = [len(e.target_event) for e in exs]
    has_gold = sum(1 for e in exs if e.answer_set is not None)
    multi_label = sum(1 for e in exs if e.answer_set and len(e.answer_set) > 1)

    topic_counts = Counter(e.topic for e in exs if e.topic)
    answer_pattern = Counter(",".join(sorted(e.answer_set)) for e in exs if e.answer_set)
    cardinality = Counter(len(e.answer_set) for e in exs if e.answer_set)
    letter_counts = Counter()
    for e in exs:
        if e.answer_set:
            for L in e.answer_set:
                letter_counts[L] += 1

    return {
        "split": split,
        "n_examples": n,
        "n_with_gold": has_gold,
        "n_multi_label": multi_label,
        "multi_label_rate": round(multi_label / n, 4) if n else 0.0,
        "n_topics": len(topic_counts),
        "docs_per_question": _stats(n_docs),
        "evidence_chars_per_question": _stats(evidence_chars),
        "target_event_chars": _stats(target_chars),
        "topic_top10": topic_counts.most_common(10),
        "answer_cardinality_distribution": dict(cardinality),
        "answer_pattern_top10": answer_pattern.most_common(10),
        "letter_marginal_counts": dict(letter_counts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    summary = analyze(args.split, args.data_root)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out = Path(args.out or Path("results") / "analysis" / f"{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
