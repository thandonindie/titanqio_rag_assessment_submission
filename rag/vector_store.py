from __future__ import annotations

from rag.embeddings import tokenize
from rag.embeddings import HashingEmbeddingModel
from rag.models import Chunk, RetrievalResult


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class InMemoryVectorStore:
    def __init__(self, embedding_model: HashingEmbeddingModel) -> None:
        self.embedding_model = embedding_model
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._vectors = self.embedding_model.embed_many(
            [f"{chunk.title}. {chunk.text}" for chunk in chunks]
        )

    def search(self, query: str, top_k: int = 2) -> list[RetrievalResult]:
        query_vector = self.embedding_model.embed(query)
        query_terms = set(tokenize(query))
        ranked = sorted(
            (
                RetrievalResult(
                    chunk=chunk,
                    score=self._hybrid_score(query_terms, query_vector, chunk, vector),
                )
                for chunk, vector in zip(self._chunks, self._vectors)
            ),
            key=lambda result: result.score,
            reverse=True,
        )
        return [result for result in ranked[:top_k] if result.score >= 0.10]

    def _hybrid_score(
        self,
        query_terms: set[str],
        query_vector: list[float],
        chunk: Chunk,
        chunk_vector: list[float],
    ) -> float:
        chunk_terms = set(tokenize(f"{chunk.title} {chunk.text}"))
        if not query_terms:
            lexical_score = 0.0
        else:
            lexical_score = len(query_terms.intersection(chunk_terms)) / len(query_terms)

        title_terms = set(tokenize(chunk.title))
        title_boost = 0.15 if query_terms.intersection(title_terms) else 0.0
        vector_score = max(0.0, cosine_similarity(query_vector, chunk_vector))
        return (0.75 * lexical_score) + (0.25 * vector_score) + title_boost
