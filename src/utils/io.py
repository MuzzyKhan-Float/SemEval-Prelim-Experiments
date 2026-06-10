"""IO helpers: write predictions in a stable JSONL format and dump metrics."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable

from .metrics import Prediction


def _serial(p: Prediction) -> dict:
    return {
        "id": p.qid,
        "pred": ",".join(sorted(p.pred_set)),
        "gold": ",".join(sorted(p.gold_set)) if p.gold_set is not None else None,
        "raw": p.raw,
    }


def _default(o):
    if isinstance(o, set):
        return sorted(o)
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Cannot serialize {type(o)}")


def write_predictions_jsonl(preds: Iterable[Prediction], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(_serial(p), ensure_ascii=False) + "\n")


def write_metrics_json(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=_default)


def write_codabench_submission(preds: Iterable[Prediction], path: str | Path) -> None:
    """Write a Codabench-friendly JSONL: {"id": qid, "answer": "A,B"} per line.

    The exact format the competition expects is documented on Codabench;
    adjust the field names here if upstream specifies otherwise.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps({
                "id": p.qid,
                "answer": ",".join(sorted(p.pred_set)),
            }, ensure_ascii=False) + "\n")
