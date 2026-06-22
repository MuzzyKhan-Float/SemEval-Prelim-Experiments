"""Aggregate baseline results into a single comparison report.

Reads every results/<baseline>/<model>/<split>/{metrics.json, predictions.jsonl,
config.snapshot.json} that exists, and writes a timestamped report folder to
results/aggregate/<YYYY-MM-DD_HHMM>/ containing:

    comparison_table.csv         tabular summary (machine-readable)
    comparison_table.pdf         same table, rendered for the thesis
    fig_per_topic.pdf            score per topic, one line per baseline
    fig_by_evidence_length.pdf   score by evidence-length bucket, one line per baseline
    fig_by_cardinality.pdf       score by gold-set cardinality, grouped bars
    fig_letter_confusion.pdf     per-letter precision/recall, one subplot per baseline
    examples.pdf                 3 right + 3 partial + 3 wrong examples per baseline

Usage:
    python scripts/aggregate_results.py
    python scripts/aggregate_results.py --split dev
    python scripts/aggregate_results.py --model Qwen/Qwen2.5-7B-Instruct
    python scripts/aggregate_results.py --out results/aggregate/custom_run
    python scripts/aggregate_results.py --seed 7
    python scripts/aggregate_results.py --examples-per-bucket 5
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

# Add project root to sys.path so we can import the data loader.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.data_loader import DEFAULT_DATA_ROOT, load_split  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASELINES = ["zero_shot", "few_shot", "cot", "rag"]
BASELINE_COLORS = {
    "zero_shot": "#10b981",  # green
    "few_shot":  "#8b5cf6",  # purple
    "cot":       "#f97316",  # orange
    "rag":       "#ec4899",  # pink
}
EVIDENCE_BUCKETS_ORDER = ["0-50k", "50k-150k", "150k-300k", "300k+"]
CARDINALITY_ORDER = ["1", "2", "3"]
LETTERS = ["A", "B", "C", "D"]
RESULTS_ROOT = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

@dataclass
class BaselineRun:
    baseline: str
    model: str
    split: str
    run_dir: Path
    metrics: dict
    predictions: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def discover_runs(split: str, model_filter: str | None) -> list[BaselineRun]:
    """Scan results/ for completed baseline runs that match the filters."""
    runs: list[BaselineRun] = []
    for baseline in BASELINES:
        baseline_dir = RESULTS_ROOT / baseline
        if not baseline_dir.is_dir():
            continue
        for model_dir in baseline_dir.iterdir():
            if not model_dir.is_dir():
                continue
            # Filesystem-safe name was made via name.replace("/", "__").
            model_name = model_dir.name.replace("__", "/")
            if model_filter and model_name != model_filter:
                continue
            split_dir = model_dir / split
            metrics_path = split_dir / "metrics.json"
            if not metrics_path.is_file():
                continue
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"  warning: bad metrics.json at {metrics_path}: {e}",
                      file=sys.stderr)
                continue

            preds: list[dict] = []
            preds_path = split_dir / "predictions.jsonl"
            if preds_path.is_file():
                with preds_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            preds.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

            cfg: dict = {}
            cfg_path = split_dir / "config.snapshot.json"
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    pass

            runs.append(BaselineRun(
                baseline=baseline, model=model_name, split=split,
                run_dir=split_dir, metrics=metrics,
                predictions=preds, config=cfg,
            ))

    # Stable canonical order: by baseline as listed in BASELINES, then model.
    runs.sort(key=lambda r: (BASELINES.index(r.baseline), r.model))
    return runs


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

TABLE_COLS = [
    "baseline", "model", "split", "n",
    "official_score", "exact_match_rate", "partial_match_rate",
    "mean_per_topic", "best_topic_score", "worst_topic_score",
    "elapsed_seconds",
]


def build_table(runs: list[BaselineRun]) -> list[dict]:
    rows = []
    for r in runs:
        m = r.metrics
        per_topic_vals = list((m.get("per_topic_score") or {}).values())
        rows.append({
            "baseline": r.baseline,
            "model": r.model,
            "split": r.split,
            "n": m.get("n", "?"),
            "official_score":     _round(m.get("official_score")),
            "exact_match_rate":   _round(m.get("exact_match_rate")),
            "partial_match_rate": _round(m.get("partial_match_rate")),
            "mean_per_topic":     _round(float(np.mean(per_topic_vals))) if per_topic_vals else "—",
            "best_topic_score":   _round(max(per_topic_vals)) if per_topic_vals else "—",
            "worst_topic_score":  _round(min(per_topic_vals)) if per_topic_vals else "—",
            "elapsed_seconds":    _round(m.get("elapsed_seconds"), 1),
        })
    return rows


def _round(x, ndigits: int = 4):
    if x is None:
        return "—"
    try:
        return round(float(x), ndigits)
    except (TypeError, ValueError):
        return x


def write_table_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_COLS)
        writer.writeheader()
        writer.writerows(rows)


def write_table_pdf(rows: list[dict], out_path: Path) -> None:
    """Render a compact at-a-glance comparison table.

    Drops model + split columns (shown in title) and the best/worst topic columns
    (still in the CSV). Keeps the most decision-relevant numbers.
    """
    if not rows:
        return
    pdf_cols = ["baseline", "n", "official_score",
                "exact_match", "partial_match", "mean_topic", "elapsed_s"]
    cell_text = []
    for r in rows:
        cell_text.append([
            r["baseline"],
            str(r["n"]),
            str(r["official_score"]),
            str(r["exact_match_rate"]),
            str(r["partial_match_rate"]),
            str(r["mean_per_topic"]),
            str(r["elapsed_seconds"]),
        ])

    fig, ax = plt.subplots(figsize=(10, max(2.4, 0.7 + 0.55 * len(rows))))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text, colLabels=pdf_cols,
        cellLoc="center", loc="center",
        colWidths=[0.16, 0.07, 0.13, 0.13, 0.13, 0.13, 0.13],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)

    # Header styling.
    for j in range(len(pdf_cols)):
        cell = table[(0, j)]
        cell.set_facecolor("#1e3a8a")
        cell.set_text_props(color="white", weight="bold")

    # Row alternation + baseline-coloured baseline cell.
    for i in range(len(rows)):
        for j in range(len(pdf_cols)):
            cell = table[(i + 1, j)]
            if i % 2 == 0:
                cell.set_facecolor("#f8fafc")
        table[(i + 1, 0)].set_text_props(
            color=BASELINE_COLORS.get(rows[i]["baseline"], "#000"), weight="bold")

    # Title block — both lines as one ax title to avoid overlap with the table.
    models = sorted({r["model"] for r in rows})
    model_str = ", ".join(models) if len(models) <= 2 else f"{len(models)} models"
    ax.set_title(
        f"Baseline comparison — split = {rows[0]['split']}\n"
        f"model: {model_str}   ·   full numbers in comparison_table.csv",
        fontsize=12, weight="bold", color="#1e3a8a", pad=14, loc="center",
    )
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def fig_per_topic(runs: list[BaselineRun], out_path: Path) -> None:
    if not runs:
        return
    # Order topics by zero-shot score if available; else by union order.
    sort_run = next((r for r in runs if r.baseline == "zero_shot"), runs[0])
    base_scores = sort_run.metrics.get("per_topic_score") or {}
    if base_scores:
        topics = sorted(base_scores.keys(), key=lambda t: base_scores[t])
    else:
        union = set()
        for r in runs:
            union.update((r.metrics.get("per_topic_score") or {}).keys())
        topics = sorted(union)
    if not topics:
        print("  skipping fig_per_topic: no per_topic_score data in any run.")
        return

    fig, ax = plt.subplots(figsize=(max(9, len(topics) * 0.32), 6.5))
    x = np.arange(len(topics))
    for r in runs:
        scores = r.metrics.get("per_topic_score") or {}
        y = [scores.get(t, np.nan) for t in topics]
        ax.plot(x, y, marker="o", linewidth=1.6, markersize=4,
                label=r.baseline, color=BASELINE_COLORS.get(r.baseline, "#000"))
    ax.set_xticks(x)
    # Truncate long topic names for readability.
    short = [t if len(t) <= 60 else t[:57] + "…" for t in topics]
    ax.set_xticklabels(short, rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("Official score (mean)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Per-topic score — split = {runs[0].split}  "
                 f"(topics sorted by zero-shot, lowest → highest)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def fig_by_evidence_length(runs: list[BaselineRun], out_path: Path) -> None:
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    drew_any = False
    for r in runs:
        d = r.metrics.get("score_by_evidence_length") or {}
        if not d:
            continue
        y = [d.get(b, np.nan) for b in EVIDENCE_BUCKETS_ORDER]
        ax.plot(EVIDENCE_BUCKETS_ORDER, y, marker="o", linewidth=2,
                markersize=8, label=r.baseline,
                color=BASELINE_COLORS.get(r.baseline, "#000"))
        drew_any = True
    if not drew_any:
        plt.close(fig)
        print("  skipping fig_by_evidence_length: no data.")
        return
    ax.set_xlabel("Evidence length bucket (chars)")
    ax.set_ylabel("Official score (mean)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Score by evidence-length bucket — split = {runs[0].split}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def fig_by_cardinality(runs: list[BaselineRun], out_path: Path) -> None:
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CARDINALITY_ORDER))
    width = 0.8 / max(1, len(runs))
    drew_any = False
    for i, r in enumerate(runs):
        d = r.metrics.get("score_by_gold_cardinality") or {}
        if not d:
            continue
        y = [d.get(k, 0) for k in CARDINALITY_ORDER]
        offset = (i - (len(runs) - 1) / 2) * width
        ax.bar(x + offset, y, width, label=r.baseline,
               color=BASELINE_COLORS.get(r.baseline, "#000"))
        drew_any = True
    if not drew_any:
        plt.close(fig)
        print("  skipping fig_by_cardinality: no data.")
        return
    ax.set_xticks(x)
    ax.set_xticklabels([f"|G| = {k}" for k in CARDINALITY_ORDER])
    ax.set_ylabel("Official score (mean)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Score by gold-set cardinality — split = {runs[0].split}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def fig_letter_confusion(runs: list[BaselineRun], out_path: Path) -> None:
    if not runs:
        return
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(max(4 * n, 5), 4.5), sharey=True)
    if n == 1:
        axes = [axes]
    drew_any = False
    for ax, r in zip(axes, runs):
        conf = r.metrics.get("confusion_by_letter") or {}
        if not conf:
            ax.axis("off")
            ax.set_title(f"{r.baseline}\n(no data)", color="#94a3b8")
            continue
        prec, rec = [], []
        for L in LETTERS:
            c = conf.get(L) or {}
            p = c.get("pred", 0); g = c.get("gold", 0); tp = c.get("tp", 0)
            prec.append(tp / p if p > 0 else 0.0)
            rec.append(tp / g if g > 0 else 0.0)
        x = np.arange(len(LETTERS))
        col = BASELINE_COLORS.get(r.baseline, "#000")
        ax.bar(x - 0.2, prec, 0.4, label="precision", color=col)
        ax.bar(x + 0.2, rec, 0.4, label="recall", color=col, alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels(LETTERS)
        ax.set_title(r.baseline)
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        drew_any = True
    if not drew_any:
        plt.close(fig)
        print("  skipping fig_letter_confusion: no data.")
        return
    fig.suptitle(f"Per-letter precision & recall — split = {runs[0].split}",
                 fontsize=13, weight="bold", color="#1e3a8a")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Examples PDF
# ---------------------------------------------------------------------------

def _score_of(pred_str: str, gold_str: str | None) -> float:
    """Replicates instance_score() for a single (pred, gold) string pair."""
    if gold_str is None:
        return float("nan")
    pred = {s.strip() for s in (pred_str or "").split(",") if s.strip()}
    gold = {s.strip() for s in (gold_str or "").split(",") if s.strip()}
    if not pred:
        return 0.0
    if pred == gold:
        return 1.0
    if pred.issubset(gold) and pred != gold:
        return 0.5
    return 0.0


def _bucket(preds: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = {"right": [], "partial": [], "wrong": []}
    for p in preds:
        s = _score_of(p.get("pred", ""), p.get("gold"))
        if s == 1.0:
            buckets["right"].append(p)
        elif s == 0.5:
            buckets["partial"].append(p)
        elif s == 0.0:
            buckets["wrong"].append(p)
    return buckets


def _sample(preds: list[dict], rng: random.Random, k: int) -> dict[str, list[dict]]:
    buckets = _bucket(preds)
    out: dict[str, list[dict]] = {}
    for name, items in buckets.items():
        rng.shuffle(items)
        out[name] = items[:k]
    return out


def _wrap_lines(text: str, max_chars: int = 95) -> list[str]:
    if not text:
        return [""]
    words = str(text).split()
    lines: list[str] = []
    line = ""
    for w in words:
        if len(line) + len(w) + 1 > max_chars:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        lines.append(line)
    return lines


def _render_example_page(pdf: PdfPages, baseline: str, category: str,
                         idx: int, pred: dict, example: Any) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    fig.patch.set_facecolor("white")

    color = BASELINE_COLORS.get(baseline, "#000")
    cat_label = {"right":   "EXACT MATCH (1.0)",
                 "partial": "PARTIAL MATCH (0.5)",
                 "wrong":   "INCORRECT (0.0)"}.get(category, category)
    fig.text(0.06, 0.965, f"{baseline}  ·  {cat_label}  ·  example {idx}",
             fontsize=14, weight="bold", color=color)
    fig.text(0.06, 0.942, f"qid: {pred.get('id', '?')}",
             fontsize=8.5, color="#475569")

    y = 0.905
    line_h = 0.018

    def add(label: str | None, text: str | None,
            *, bold: bool = False, color: str = "#0f172a",
            indent: float = 0.0, max_chars: int | None = None) -> None:
        nonlocal y
        if max_chars and text and len(text) > max_chars:
            text = text[:max_chars].rstrip() + " …"
        if label:
            fig.text(0.06 + indent, y, label, fontsize=9, weight="bold",
                     color="#1e3a8a")
            y -= line_h
        if text:
            for line in _wrap_lines(text, max_chars=95):
                if y < 0.06:    # ran out of page
                    return
                fig.text(0.06 + indent, y, line, fontsize=9, color=color,
                         weight=("bold" if bold else "normal"))
                y -= line_h
        y -= line_h * 0.3

    target = getattr(example, "target_event", "<example not found>") \
        if example else "<example not found>"
    add("Target event", target)

    if example:
        opts = getattr(example, "options", {}) or {}
        add("Hypothesis set (options)", None)
        for L in LETTERS:
            add(None, f"{L}. {opts.get(L, '')}", indent=0.02, max_chars=260)

    gold = {s for s in (pred.get("gold") or "").split(",") if s}
    pick = {s for s in (pred.get("pred") or "").split(",") if s}
    correct = sorted(pick & gold)
    incorrect = sorted(pick - gold)
    missed = sorted(gold - pick)

    add("Gold set",          ", ".join(sorted(gold)) or "(none)")
    add("Predicted set",     ", ".join(sorted(pick)) or "(empty)")
    add("Correct picks",     ", ".join(correct)   or "(none)", color="#065f46")
    add("Incorrect picks",   ", ".join(incorrect) or "(none)", color="#9f1239")
    add("Missed correct",    ", ".join(missed)    or "(none)", color="#9a3412")
    add("Instance score", f"{_score_of(pred.get('pred',''), pred.get('gold')):.1f}",
        bold=True)

    if example:
        docs = getattr(example, "docs", []) or []
        add(f"Evidence sources ({len(docs)} docs shown to model)", None)
        for i, d in enumerate(docs[:25], 1):
            title = (getattr(d, "title", "") or "(untitled)").strip()
            source = (getattr(d, "source", "") or "?").strip()
            add(None, f"[Doc {i}] {source} — {title}",
                indent=0.02, max_chars=110)
        if len(docs) > 25:
            add(None, f"... and {len(docs) - 25} more documents", indent=0.02)

    raw = pred.get("raw") or ""
    if raw:
        if len(raw) > 220:
            raw = "…" + raw[-220:]
        fig.text(0.06, 0.035, f"raw model output: {raw}",
                 fontsize=7, color="#64748b", family="monospace")

    pdf.savefig(fig)
    plt.close(fig)


def build_examples_pdf(runs: list[BaselineRun], out_path: Path,
                       seed: int = 7, k: int = 3) -> None:
    if not runs:
        return
    rng = random.Random(seed)
    split = runs[0].split
    print(f"  loading dataset split={split} for example context...")
    try:
        exs = load_split(split, DEFAULT_DATA_ROOT)
        qid_to_example = {e.qid: e for e in exs}
    except Exception as e:
        print(f"  warning: could not load dataset (target_event/options will be missing): {e}")
        qid_to_example = {}

    with PdfPages(out_path) as pdf:
        # Cover page
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.58, "Per-baseline examples",
                 ha="center", fontsize=22, weight="bold", color="#1e3a8a")
        fig.text(0.5, 0.53, f"split = {split}",
                 ha="center", fontsize=12, color="#475569")
        fig.text(0.5, 0.49,
                 f"{k} exact-match + {k} partial + {k} incorrect per baseline",
                 ha="center", fontsize=11, color="#475569")
        fig.text(0.5, 0.45,
                 "Examples sampled with a fixed seed for reproducibility",
                 ha="center", fontsize=9, style="italic", color="#64748b")
        fig.text(0.5, 0.40,
                 "Baselines included: " + ", ".join(r.baseline for r in runs),
                 ha="center", fontsize=10, color="#0f172a")
        pdf.savefig(fig)
        plt.close(fig)

        for r in runs:
            samples = _sample(r.predictions, rng, k=k)
            for category in ("right", "partial", "wrong"):
                items = samples.get(category, [])
                if not items:
                    fig = plt.figure(figsize=(8.5, 11))
                    fig.patch.set_facecolor("white")
                    fig.text(0.5, 0.5,
                             f"{r.baseline} · {category}: no examples in this category",
                             ha="center", fontsize=12, color="#94a3b8")
                    pdf.savefig(fig)
                    plt.close(fig)
                    continue
                for i, pred in enumerate(items, 1):
                    ex = qid_to_example.get(pred.get("id"))
                    _render_example_page(pdf, r.baseline, category, i, pred, ex)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev",
                    help="Dataset split to aggregate (default: dev).")
    ap.add_argument("--model", default=None,
                    help="Filter to one model name, e.g. Qwen/Qwen2.5-7B-Instruct.")
    ap.add_argument("--out", default=None,
                    help="Output folder. Default: results/aggregate/<YYYY-MM-DD_HHMM>/")
    ap.add_argument("--seed", type=int, default=7,
                    help="Random seed for example sampling (default: 7).")
    ap.add_argument("--examples-per-bucket", type=int, default=3,
                    help="Examples per right/partial/wrong bucket per baseline (default: 3).")
    args = ap.parse_args()

    runs = discover_runs(args.split, args.model)

    if not runs:
        print(f"\nNo baseline runs found under {RESULTS_ROOT} for split='{args.split}'.")
        print("Run a baseline first, e.g.:")
        print("  python -m src.baselines.zero_shot.run --config configs/zero_shot.yaml")
        sys.exit(0)

    out_dir = Path(args.out) if args.out else \
        RESULTS_ROOT / "aggregate" / datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nAggregating {len(runs)} run(s) into {out_dir}")
    for r in runs:
        score = r.metrics.get("official_score")
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)
        print(f"  - {r.baseline:10s}  {r.model:35s}  {r.split:6s}  score={score_str}")

    rows = build_table(runs)
    write_table_csv(rows, out_dir / "comparison_table.csv")
    write_table_pdf(rows, out_dir / "comparison_table.pdf")
    print("  wrote comparison_table.{csv,pdf}")

    fig_per_topic(runs,           out_dir / "fig_per_topic.pdf");           print("  wrote fig_per_topic.pdf")

    fig_by_evidence_length(runs,  out_dir / "fig_by_evidence_length.pdf");  print("  wrote fig_by_evidence_length.pdf")
    fig_by_cardinality(runs,      out_dir / "fig_by_cardinality.pdf");      print("  wrote fig_by_cardinality.pdf")
    fig_letter_confusion(runs,    out_dir / "fig_letter_confusion.pdf");    print("  wrote fig_letter_confusion.pdf")

    build_examples_pdf(runs, out_dir / "examples.pdf",
                       seed=args.seed, k=args.examples_per_bucket)
    print("  wrote examples.pdf")

    found = {r.baseline for r in runs}
    missing = [b for b in BASELINES if b not in found]
    if missing:
        note = (f"Only {len(runs)} of 4 baselines available.\n"
                f"Missing: {', '.join(missing)}.\n"
                f"Re-run this script after the remaining baselines have finished.\n")
        (out_dir / "NOTE.txt").write_text(note, encoding="utf-8")
        print(f"  wrote NOTE.txt ({len(missing)} baseline(s) missing)")

    print(f"\nDone. Files written to {out_dir}")


if __name__ == "__main__":
    main()
                                                                                   