"""Dataset loader for SemEval-2026 Task 12 (Abductive Event Reasoning).

Real upstream layout (https://github.com/sooo66/semeval2026-task12-dataset):

    <root>/<split>_data/questions.jsonl   # one question per line
    <root>/<split>_data/docs.json         # list of {topic_id, topic, docs:[...]}

Question record (from upstream README):

    {
      "topic_id": 11,
      "id": "q-101",
      "target_event": "...",
      "option_A": "...",
      "option_B": "...",
      "option_C": "...",
      "option_D": "...",
      "golden_answer": "A,B"   # may be missing on test split
    }

Documents are stored separately and joined on ``topic_id``. ``golden_answer``
is COMMA-SEPARATED and may contain MULTIPLE correct options.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

# Default location relative to project root.
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "semeval2026-task12-dataset"

# Map our friendly split name -> upstream folder name.
_SPLIT_DIRS = {
    "train": "train_data",
    "dev": "dev_data",
    "test": "test_data",
    "sample": "sample_data",
}


@dataclass
class Document:
    """One retrieved evidence document for a topic."""
    id: str
    title: str
    snippet: str
    content: str
    source: str = ""
    link: str = ""

    def text(self) -> str:
        """Best textual representation: prefer ``content``, fall back to snippet."""
        return self.content.strip() or self.snippet.strip()


@dataclass
class Example:
    """One AER multiple-choice question, joined with its evidence docs."""

    qid: str                    # unique question id (e.g. "q-101")
    topic_id: int               # links the question to its docs
    topic: str                  # short topic description (from docs.json)
    target_event: str           # the event whose direct cause we must identify
    options: dict[str, str]     # {"A": "...", "B": "...", "C": "...", "D": "..."}
    option_ids: list[str]       # ["A","B","C","D"] in canonical order
    answer_set: set[str] | None # {"A","B"} for "A,B"; None on blind test
    answer_raw: str | None      # original string, e.g. "A,B"
    docs: list[Document] = field(default_factory=list)

    @property
    def evidence(self) -> list[str]:
        """Backward-compatible: list of plain-text evidence strings."""
        return [d.text() for d in self.docs if d.text()]

    @property
    def answer(self) -> str | None:
        """Backward-compatible single-letter answer (only meaningful when len==1)."""
        if not self.answer_set:
            return self.answer_raw
        if len(self.answer_set) == 1:
            return next(iter(self.answer_set))
        return self.answer_raw  # multi-letter, return original "A,B"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LETTERS = ["A", "B", "C", "D"]


def _resolve_split_dir(data_root: os.PathLike | str, split: str) -> Path:
    root = Path(data_root)
    folder = _SPLIT_DIRS.get(split, split)
    sd = root / folder
    if not sd.is_dir():
        raise FileNotFoundError(
            f"Split directory not found: {sd}. "
            f"Did you clone the dataset into {root}?\n"
            f"Expected one of: {list(_SPLIT_DIRS.values())}"
        )
    if not (sd / "questions.jsonl").is_file() or not (sd / "docs.json").is_file():
        raise FileNotFoundError(
            f"Expected questions.jsonl and docs.json under {sd}"
        )
    return sd


def _parse_answer_field(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    parts = [p.strip().upper() for p in str(raw).split(",")]
    parts = [p for p in parts if p]
    return set(parts) if parts else None


def _load_topic_index(docs_path: Path) -> dict[int, dict[str, Any]]:
    with docs_path.open("r", encoding="utf-8") as f:
        topics = json.load(f)
    index: dict[int, dict[str, Any]] = {}
    for t in topics:
        index[int(t["topic_id"])] = t
    return index


def _make_document(d: dict[str, Any]) -> Document:
    return Document(
        id=str(d.get("id", "")),
        title=str(d.get("title", "")),
        snippet=str(d.get("snippet", "")),
        content=str(d.get("content", "")),
        source=str(d.get("source", "")),
        link=str(d.get("link", "")),
    )


def _make_example(q: dict[str, Any], topic: dict[str, Any] | None) -> Example:
    options = {L: str(q.get(f"option_{L}", "")) for L in _LETTERS}
    answer_raw = q.get("golden_answer")
    return Example(
        qid=str(q.get("id", "")),
        topic_id=int(q.get("topic_id", -1)),
        topic=str(topic.get("topic", "")) if topic else "",
        target_event=str(q.get("target_event", "")),
        options=options,
        option_ids=list(_LETTERS),
        answer_set=_parse_answer_field(answer_raw),
        answer_raw=str(answer_raw) if answer_raw is not None else None,
        docs=[_make_document(d) for d in (topic.get("docs", []) if topic else [])],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_split(
    split: str,
    data_root: os.PathLike | str = DEFAULT_DATA_ROOT,
    limit: int | None = None,
) -> list[Example]:
    """Load all examples for a split (``train`` / ``dev`` / ``test`` / ``sample``)."""
    sd = _resolve_split_dir(data_root, split)
    topics = _load_topic_index(sd / "docs.json")
    out: list[Example] = []
    with (sd / "questions.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            topic = topics.get(int(q.get("topic_id", -1)))
            out.append(_make_example(q, topic))
            if limit is not None and len(out) >= limit:
                break
    return out


def iter_split(split: str, data_root: os.PathLike | str = DEFAULT_DATA_ROOT) -> Iterable[Example]:
    """Streaming variant of :func:`load_split`."""
    sd = _resolve_split_dir(data_root, split)
    topics = _load_topic_index(sd / "docs.json")
    with (sd / "questions.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            topic = topics.get(int(q.get("topic_id", -1)))
            yield _make_example(q, topic)


def load_reference(data_root: os.PathLike | str = DEFAULT_DATA_ROOT) -> dict[str, set[str]]:
    """Load the held-out test reference (qid -> answer set), if available."""
    path = Path(data_root) / "reference.jsonl"
    if not path.exists():
        return {}
    out: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ans = _parse_answer_field(r.get("answer") or r.get("golden_answer"))
            if ans is not None:
                out[str(r["id"])] = ans
    return out


if __name__ == "__main__":
    import argparse, pprint

    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--limit", type=int, default=2)
    args = p.parse_args()

    exs = load_split(args.split, args.data_root, limit=args.limit)
    print(f"Loaded {len(exs)} examples from split={args.split}")
    for ex in exs:
        pprint.pprint({
            "qid": ex.qid,
            "topic_id": ex.topic_id,
            "topic": ex.topic,
            "target_event": ex.target_event,
            "options": ex.options,
            "answer_set": ex.answer_set,
            "n_docs": len(ex.docs),
            "first_doc_title": ex.docs[0].title if ex.docs else None,
        })
