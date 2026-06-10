"""Evaluation metrics for SemEval-2026 Task 12.

Per the upstream README, scoring is at the instance level using exact + partial
matching over the predicted answer set:

    1.0 if P == G                            (exact match)
    0.5 if P is a non-empty PROPER subset of G
         (i.e. P is a strict subset, AND P contains no incorrect option)
    0.0 otherwise (any incorrect option in P, or P is empty)

The final score is the mean of per-instance scores.

We also expose a few diagnostic breakdowns useful for thesis analysis:
- per-topic score
- score by gold-set cardinality (1 vs. multi-label)
- score by evidence length bucket
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import Iterable

from .data_loader import Example


@dataclass
class Prediction:
    qid: str
    pred_set: set[str] = field(default_factory=set)   # e.g. {"A","B"}
    gold_set: set[str] | None = None                  # None on blind test
    raw: str | None = None                            # raw model output


# ---------------------------------------------------------------------------
# Scoring primitives
# ---------------------------------------------------------------------------

def instance_score(pred: set[str], gold: set[str]) -> float:
    """Official scoring rule from the upstream README."""
    if not pred:
        return 0.0
    if pred == gold:
        return 1.0
    if pred.issubset(gold) and pred != gold:
        # non-empty proper subset, with no incorrect option
        return 0.5
    return 0.0


def average_score(preds: Iterable[Prediction]) -> float:
    scored = [instance_score(p.pred_set, p.gold_set) for p in preds if p.gold_set is not None]
    return mean(scored) if scored else float("nan")


def exact_match_rate(preds: Iterable[Prediction]) -> float:
    scored = [int(p.pred_set == p.gold_set) for p in preds if p.gold_set is not None]
    return mean(scored) if scored else float("nan")


def partial_match_rate(preds: Iterable[Prediction]) -> float:
    """Rate of instances scoring exactly 0.5."""
    scored = [int(instance_score(p.pred_set, p.gold_set) == 0.5)
              for p in preds if p.gold_set is not None]
    return mean(scored) if scored else float("nan")


# ---------------------------------------------------------------------------
# Breakdowns
# ---------------------------------------------------------------------------

def per_topic_score(preds: list[Prediction], examples: list[Example]) -> dict[str, float]:
    qid2topic = {e.qid: e.topic for e in examples}
    bucket: dict[str, list[float]] = defaultdict(list)
    for p in preds:
        if p.gold_set is None:
            continue
        topic = qid2topic.get(p.qid, "_unknown")
        bucket[topic].append(instance_score(p.pred_set, p.gold_set))
    return {t: mean(v) for t, v in bucket.items()}


def score_by_gold_cardinality(preds: list[Prediction]) -> dict[int, float]:
    bucket: dict[int, list[float]] = defaultdict(list)
    for p in preds:
        if p.gold_set is None:
            continue
        bucket[len(p.gold_set)].append(instance_score(p.pred_set, p.gold_set))
    return {k: mean(v) for k, v in bucket.items()}


_EVIDENCE_BUCKETS = [
    (0, 50_000, "0-50k"),
    (50_000, 150_000, "50k-150k"),
    (150_000, 300_000, "150k-300k"),
    (300_000, float("inf"), "300k+"),
]


def score_by_evidence_length(
    preds: list[Prediction], examples: list[Example]
) -> dict[str, float]:
    qid2len = {e.qid: sum(len(d.text()) for d in e.docs) for e in examples}
    bucket: dict[str, list[float]] = defaultdict(list)
    for p in preds:
        if p.gold_set is None:
            continue
        n = qid2len.get(p.qid, 0)
        name = next(name for lo, hi, name in _EVIDENCE_BUCKETS if lo <= n < hi)
        bucket[name].append(instance_score(p.pred_set, p.gold_set))
    return {b: mean(v) for b, v in bucket.items()}


def confusion_by_letter(preds: list[Prediction]) -> dict[str, dict[str, int]]:
    """Per-letter precision / recall raw counts: how often is each letter
    predicted vs. how often is it gold."""
    counts = {L: {"pred": 0, "gold": 0, "tp": 0} for L in "ABCD"}
    for p in preds:
        if p.gold_set is None:
            continue
        for L in "ABCD":
            in_pred = L in p.pred_set
            in_gold = L in p.gold_set
            if in_pred:
                counts[L]["pred"] += 1
            if in_gold:
                counts[L]["gold"] += 1
            if in_pred and in_gold:
                counts[L]["tp"] += 1
    return counts


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

def summarize(preds: list[Prediction], examples: list[Example]) -> dict:
    return {
        "n": len(preds),
        "n_with_gold": sum(1 for p in preds if p.gold_set is not None),
        "official_score": average_score(preds),
        "exact_match_rate": exact_match_rate(preds),
        "partial_match_rate": partial_match_rate(preds),
        "per_topic_score": per_topic_score(preds, examples),
        "score_by_gold_cardinality": {str(k): v for k, v in score_by_gold_cardinality(preds).items()},
        "score_by_evidence_length": score_by_evidence_length(preds, examples),
        "confusion_by_letter": confusion_by_letter(preds),
    }
