"""RAG layer: paragraph chunking + sentence-transformers embeddings + cosine retrieval."""
from __future__ import annotations
import re
from dataclasses import dataclass
import numpy as np

from topics import Section


EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:
    text: str
    topic: str
    raw: str


def _split_paragraphs(body: str) -> list[str]:
    paras = re.split(r"\n\s*\n", body.strip())
    return [p.strip() for p in paras if p.strip()]


def chunk_sections(sections: list[Section]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in sections:
        for p in _split_paragraphs(s.body):
            chunks.append(Chunk(
                text=f"[Topic: {s.title}]\n{p}",
                topic=s.title,
                raw=p,
            ))
    return chunks


class RagIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._normed = embeddings / norms
        self._model = None

    def _embed_query(self, query: str) -> np.ndarray:
        from sentence_transformers import SentenceTransformer
        if self._model is None:
            self._model = SentenceTransformer(EMBED_MODEL_NAME)
        v = self._model.encode([query], show_progress_bar=False)[0]
        n = np.linalg.norm(v) or 1.0
        return v / n

    def retrieve(self, query: str, k: int = 4, topic_filter: str | None = None) -> list[Chunk]:
        qv = self._embed_query(query)
        sims = self._normed @ qv
        if topic_filter is not None:
            mask = np.array([c.topic == topic_filter for c in self.chunks])
            if mask.any():
                sims = np.where(mask, sims, -np.inf)
        order = np.argsort(-sims)[:k]
        return [self.chunks[i] for i in order if sims[i] > -np.inf]

    def chunks_for_topic(self, topic: str) -> list[Chunk]:
        return [c for c in self.chunks if c.topic == topic]


def build_index(chunks: list[Chunk]) -> RagIndex:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [c.text for c in chunks]
    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    idx = RagIndex(chunks, embs)
    idx._model = model
    return idx
