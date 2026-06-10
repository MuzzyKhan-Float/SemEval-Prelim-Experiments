"""Per-question RAG retriever for the AER task.

For each question we treat that topic's evidence documents as the corpus,
chunk them, embed with a sentence-transformer, and retrieve the top-k chunks
most relevant to a query derived from the target event.

Each retrieved chunk remembers its source document (title + index) so the
prompt can cite it back to the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from src.utils.data_loader import Document


@dataclass
class Chunk:
    doc_idx: int        # 1-based, into the original doc list
    doc_title: str
    text: str


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    out: list[Chunk] = []
    for di, doc in enumerate(docs, start=1):
        body = doc.content.strip() or doc.snippet.strip()
        for c in chunk_text(body, chunk_size, overlap):
            out.append(Chunk(doc_idx=di, doc_title=doc.title, text=c))
    return out


class DenseRetriever:
    """Sentence-transformer + cosine similarity. No FAISS needed at this scale."""

    def __init__(self, encoder_name: str):
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(encoder_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        emb = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def top_k(self, query: str, chunks: list[Chunk], k: int) -> list[Chunk]:
        if not chunks:
            return []
        chunk_emb = self.encode([c.text for c in chunks])
        q_emb = self.encode([query])
        scores = (chunk_emb @ q_emb.T).flatten()
        order = np.argsort(-scores)[:k]
        return [chunks[i] for i in order]
