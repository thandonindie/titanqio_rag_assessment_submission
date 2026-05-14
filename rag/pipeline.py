from __future__ import annotations

from pathlib import Path

from rag.data_loader import chunk_documents, load_documents
from rag.embeddings import HashingEmbeddingModel
from rag.generator import GroundedAnswerGenerator
from rag.models import RagResponse
from rag.vector_store import InMemoryVectorStore


class RagPipeline:
    def __init__(self, dataset_path: str | Path, top_k: int = 2) -> None:
        self.dataset_path = Path(dataset_path)
        self.top_k = top_k
        self.embedding_model = HashingEmbeddingModel()
        self.vector_store = InMemoryVectorStore(self.embedding_model)
        self.generator = GroundedAnswerGenerator()

    def ingest(self) -> None:
        documents = load_documents(self.dataset_path)
        chunks = chunk_documents(documents)
        self.vector_store.index(chunks)

    def ask(self, question: str) -> RagResponse:
        retrieved = self.vector_store.search(question, top_k=self.top_k)
        answer = self.generator.generate(question, retrieved)
        return RagResponse(question=question, answer=answer, retrieved=retrieved)
