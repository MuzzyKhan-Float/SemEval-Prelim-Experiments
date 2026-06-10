"""Retrieval-augmented baseline runner.

For each question, we chunk + embed that topic's evidence, retrieve the top-k
chunks most relevant to the target event, then run a multi-letter prompt on
just the retrieved chunks.

Usage:
    python -m src.baselines.rag.run --config configs/rag.yaml
"""

from __future__ import annotations

from src.baselines.rag.retriever import DenseRetriever, chunk_documents
from src.baselines.run_common import run_baseline
from src.utils.data_loader import Example
from src.utils.prompting import format_options, load_template


_RETRIEVER: DenseRetriever | None = None


def _get_retriever(cfg: dict) -> DenseRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = DenseRetriever(cfg["retriever"]["encoder"])
    return _RETRIEVER


def build_prompt(ex: Example, cfg: dict) -> str:
    rcfg = cfg["retriever"]
    chunks = chunk_documents(ex.docs, rcfg["chunk_size"], rcfg["chunk_overlap"])
    query = rcfg["query_template"].format(target_event=ex.target_event.strip())
    top = _get_retriever(cfg).top_k(query, chunks, rcfg["top_k"])

    retrieved = "\n\n".join(
        f"[Doc {c.doc_idx} | chunk {i + 1}] {c.doc_title}\n{c.text.strip()}"
        for i, c in enumerate(top)
    ) or "(no evidence retrieved)"

    template = load_template(cfg["prompt"]["template"])
    return template.format(
        target_event=ex.target_event.strip(),
        evidence=retrieved,
        options=format_options(ex.options),
        topic=ex.topic,
        top_k=rcfg["top_k"],
    )


if __name__ == "__main__":
    run_baseline(build_prompt, baseline_name="rag")
