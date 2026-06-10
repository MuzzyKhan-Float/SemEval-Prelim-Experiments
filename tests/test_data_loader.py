"""Tests for the data loader against synthetic split files.

These tests do NOT require the upstream dataset to be cloned; they create a
small fixture in a temp dir matching the upstream layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.data_loader import load_split


@pytest.fixture
def tmp_dataset(tmp_path: Path) -> Path:
    sd = tmp_path / "dev_data"
    sd.mkdir()

    # docs.json: list of topic objects
    docs = [
        {
            "topic_id": 7,
            "topic": "demo topic",
            "docs": [
                {"id": "d1", "title": "title-1", "snippet": "s1", "content": "Heavy rain hit the area."},
                {"id": "d2", "title": "title-2", "snippet": "s2", "content": "The bridge collapsed at noon."},
            ],
        }
    ]
    (sd / "docs.json").write_text(json.dumps(docs), encoding="utf-8")

    # questions.jsonl
    q = {
        "topic_id": 7,
        "id": "q-001",
        "target_event": "A bridge collapsed.",
        "option_A": "A flash flood overwhelmed supports.",
        "option_B": "Long-running corrosion of supports.",
        "option_C": "A meteor strike.",
        "option_D": "Overweight truck crossing.",
        "golden_answer": "A,B",
    }
    (sd / "questions.jsonl").write_text(json.dumps(q) + "\n", encoding="utf-8")
    return tmp_path


def test_load_split_basic(tmp_dataset):
    exs = load_split("dev", tmp_dataset)
    assert len(exs) == 1
    ex = exs[0]
    assert ex.qid == "q-001"
    assert ex.topic_id == 7
    assert ex.topic == "demo topic"
    assert ex.option_ids == ["A", "B", "C", "D"]
    assert ex.options["A"].startswith("A flash flood")
    assert ex.answer_set == {"A", "B"}
    assert ex.answer_raw == "A,B"
    assert len(ex.docs) == 2
    assert "Heavy rain" in ex.docs[0].content


def test_evidence_property(tmp_dataset):
    ex = load_split("dev", tmp_dataset)[0]
    assert isinstance(ex.evidence, list)
    assert any("bridge" in s.lower() for s in ex.evidence)


def test_load_split_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split("dev", tmp_path)
