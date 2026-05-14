from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: int
    title: str
    content: str


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: int
    title: str
    text: str


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class RagResponse:
    question: str
    answer: str
    retrieved: list[RetrievalResult]
