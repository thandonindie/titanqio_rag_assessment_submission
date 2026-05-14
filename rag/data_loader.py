from __future__ import annotations

import json
from pathlib import Path

from rag.models import Chunk, Document


def load_documents(path: str | Path) -> list[Document]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    documents: list[Document] = []
    for item in raw_items:
        documents.append(
            Document(
                id=int(item["id"]),
                title=str(item["title"]).strip(),
                content=str(item["content"]).strip(),
            )
        )
    return documents


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    """Chunk records for retrieval.

    The supplied assessment dataset is already short and semantically atomic,
    so each JSON record becomes one chunk. For larger documents this function
    is the place to add token-window chunking with overlap.
    """

    return [
        Chunk(
            id=f"doc-{document.id}-chunk-1",
            document_id=document.id,
            title=document.title,
            text=document.content,
        )
        for document in documents
    ]
