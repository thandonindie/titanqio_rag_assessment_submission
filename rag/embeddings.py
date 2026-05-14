from __future__ import annotations

import hashlib
import math
import re
from collections import Counter


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)?")

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "does",
    "for",
    "from",
    "how",
    "in",
    "include",
    "is",
    "it",
    "main",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "titanqio",
    "to",
    "use",
    "used",
    "uses",
    "using",
    "what",
    "where",
    "with",
    "s",
}


def normalize_token(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return f"{token[:-3]}y"
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("s") and len(token) > 3:
        token = token[:-1]

    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = [token.lower() for token in TOKEN_RE.findall(text)]
    expanded: list[str] = []
    for token in tokens:
        normalized = normalize_token(token)
        if normalized not in STOP_WORDS:
            expanded.append(normalized)
        if "-" in token:
            expanded.extend(
                normalize_token(part)
                for part in token.split("-")
                if part and normalize_token(part) not in STOP_WORDS
            )
    return expanded


class HashingEmbeddingModel:
    """Small deterministic embedding model for the assessment demo.

    It creates sparse hashed bag-of-words vectors and normalizes them so cosine
    similarity can be used for vector retrieval. In production, this class can
    be replaced by Azure OpenAI/OpenAI embedding calls without changing the rest
    of the RAG pipeline.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        counts = Counter(tokenize(text))
        vector = [0.0] * self.dimensions

        for token, count in counts.items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]
