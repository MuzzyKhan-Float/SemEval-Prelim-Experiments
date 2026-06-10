"""Shared prompt-rendering helpers used by every baseline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .data_loader import Document, Example


PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def load_template(name: str) -> str:
    """Load a prompt template from prompts/<name>.txt."""
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _doc_block(idx: int, doc: Document, max_chars: int) -> str:
    body = (doc.content.strip() or doc.snippet.strip())
    if max_chars and len(body) > max_chars:
        body = body[:max_chars].rstrip() + " ...[truncated]"
    head = f"[Doc {idx}]"
    if doc.title:
        head += f" {doc.title}"
    if doc.source:
        head += f" — {doc.source}"
    return f"{head}\n{body}"


def format_evidence_from_docs(
    docs: list[Document],
    *,
    max_total_chars: int | None = None,
    max_chars_per_doc: int = 4000,
) -> str:
    """Render docs as a numbered list, with per-doc and total truncation."""
    blocks: list[str] = []
    used = 0
    for i, d in enumerate(docs, start=1):
        block = _doc_block(i, d, max_chars_per_doc)
        if max_total_chars is not None and used + len(block) > max_total_chars:
            blocks.append(f"[Doc {i}] (omitted, total budget exceeded)")
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def format_evidence(evidence: list[str], max_chars: int | None = None) -> str:
    """Plain-text variant: render a list of strings as numbered docs."""
    blocks: list[str] = []
    used = 0
    for i, ev in enumerate(evidence, start=1):
        chunk = f"[Doc {i}] {ev.strip()}"
        if max_chars is not None and used + len(chunk) > max_chars:
            blocks.append(f"[Doc {i}] (truncated)")
            break
        blocks.append(chunk)
        used += len(chunk)
    return "\n\n".join(blocks)


def format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{L}. {options[L]}" for L in ("A", "B", "C", "D") if L in options)


def render(
    template: str,
    example: Example,
    *,
    extras: dict | None = None,
    max_total_evidence_chars: int | None = None,
    max_chars_per_doc: int = 4000,
) -> str:
    """Substitute the standard placeholders in a template."""
    extras = extras or {}
    return template.format(
        target_event=example.target_event.strip(),
        evidence=format_evidence_from_docs(
            example.docs,
            max_total_chars=max_total_evidence_chars,
            max_chars_per_doc=max_chars_per_doc,
        ),
        options=format_options(example.options),
        topic=example.topic,
        **extras,
    )


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

# Match an "Answer: ..." line and capture everything to end-of-line.
_ANSWER_LINE = re.compile(r"(?im)^\s*(?:final\s+)?answer\s*[:\-]\s*(.+)$")
# Anything that looks like a single option letter
_LETTER_TOKEN = re.compile(r"\b([A-D])\b")


def parse_answer_set(text: str, valid: Iterable[str] = ("A", "B", "C", "D")) -> set[str]:
    """Pull a set of option letters out of the model's free-form output.

    Strategy:
        1. Look for the LAST line of the form "Answer: X[,Y,...]" and parse
           every valid letter on that line.
        2. If no such line, parse every valid letter from the WHOLE text.
        3. Return the resulting set (possibly empty).
    """
    valid_set = set(valid)
    matches = _ANSWER_LINE.findall(text or "")
    target = matches[-1] if matches else (text or "")
    found = {m for m in _LETTER_TOKEN.findall(target) if m in valid_set}
    return found
