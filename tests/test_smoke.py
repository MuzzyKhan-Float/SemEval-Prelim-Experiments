"""Smoke tests that don't require the LLM backend.

Run with:
    pytest -q tests/
"""

from __future__ import annotations

from src.utils.data_loader import Document, Example
from src.utils.metrics import Prediction, average_score, instance_score, summarize
from src.utils.prompting import (
    format_evidence_from_docs,
    format_options,
    parse_answer_set,
)


# --- prompt formatting ---

def test_format_options_basic():
    out = format_options({"A": "foo", "B": "bar", "C": "baz", "D": "qux"})
    assert out == "A. foo\nB. bar\nC. baz\nD. qux"


def test_format_evidence_truncates():
    docs = [
        Document(id="d1", title="t1", snippet="", content="a" * 5000, source=""),
        Document(id="d2", title="t2", snippet="", content="b" * 5000, source=""),
    ]
    out = format_evidence_from_docs(docs, max_total_chars=2000, max_chars_per_doc=1000)
    assert "[Doc 1] t1" in out
    # second doc should be omitted because the per-doc-truncated first doc
    # already exhausts the total budget
    assert "omitted" in out or "[Doc 2]" not in out


# --- answer parsing ---

def test_parse_single_letter():
    assert parse_answer_set("Answer: B") == {"B"}


def test_parse_multi_letter():
    assert parse_answer_set("Answer: A,C") == {"A", "C"}


def test_parse_with_spaces():
    assert parse_answer_set("Final answer: A, B, D") == {"A", "B", "D"}


def test_parse_with_reasoning_picks_last_answer_line():
    text = "Step 1...\nThinking...\nMaybe A or B.\nFinal answer: C,D"
    assert parse_answer_set(text) == {"C", "D"}


def test_parse_no_answer_line_falls_back_to_letters():
    assert parse_answer_set("Option A is correct.") == {"A"}


def test_parse_unknown_returns_empty():
    assert parse_answer_set("nothing useful here") == set()


# --- scoring ---

def test_instance_score_exact():
    assert instance_score({"A", "B"}, {"A", "B"}) == 1.0


def test_instance_score_partial_proper_subset():
    assert instance_score({"A"}, {"A", "B"}) == 0.5


def test_instance_score_with_incorrect_letter():
    assert instance_score({"A", "C"}, {"A", "B"}) == 0.0


def test_instance_score_empty_pred():
    assert instance_score(set(), {"A"}) == 0.0


def test_average_score_basic():
    preds = [
        Prediction("1", {"A"}, {"A"}),         # 1.0
        Prediction("2", {"A"}, {"A", "B"}),    # 0.5
        Prediction("3", {"C"}, {"A", "B"}),    # 0.0
    ]
    assert abs(average_score(preds) - (1.0 + 0.5 + 0.0) / 3) < 1e-9


def test_summarize_smoke():
    exs = [
        Example(qid="1", topic_id=1, topic="t", target_event="e",
                options={"A":"a","B":"b","C":"c","D":"d"},
                option_ids=list("ABCD"),
                answer_set={"A"}, answer_raw="A", docs=[]),
    ]
    preds = [Prediction("1", {"A"}, {"A"})]
    s = summarize(preds, exs)
    assert s["official_score"] == 1.0
    assert s["exact_match_rate"] == 1.0
