from __future__ import annotations

import json
import os
import urllib.request

from rag.embeddings import tokenize
from rag.models import RetrievalResult


class GroundedAnswerGenerator:
    def generate(self, question: str, retrieved: list[RetrievalResult]) -> str:
        if not retrieved:
            return (
                "I could not find an answer in the supplied TitanQIO dataset. "
                "To avoid hallucination, I will not answer from outside knowledge."
            )

        if os.getenv("OLLAMA_MODEL"):
            try:
                return self._generate_with_ollama(question, retrieved)
            except Exception:
                # Keep the assessment demo reliable when Ollama is not running.
                pass

        if os.getenv("OPENAI_API_KEY"):
            try:
                return self._generate_with_openai(question, retrieved)
            except Exception:
                # Keep the assessment demo reliable when a key or network is unavailable.
                pass

        return self._generate_locally(question, retrieved)

    def _generate_locally(self, question: str, retrieved: list[RetrievalResult]) -> str:
        query_terms = set(tokenize(question))
        best = retrieved[0]
        sentences = [sentence.strip() for sentence in best.chunk.text.split(".") if sentence.strip()]
        selected = [
            sentence
            for sentence in sentences
            if query_terms.intersection(tokenize(sentence)) or query_terms.intersection(tokenize(best.chunk.title))
        ]
        if not selected:
            selected = sentences[:2]

        answer = ". ".join(selected).strip()
        if answer and not answer.endswith("."):
            answer += "."
        return f"{answer} Source: {best.chunk.title}."

    def _format_context(self, retrieved: list[RetrievalResult]) -> str:
        return "\n\n".join(
            f"[{item.chunk.title} | score={item.score:.3f}]\n{item.chunk.text}"
            for item in retrieved
        )

    def _generate_with_ollama(self, question: str, retrieved: list[RetrievalResult]) -> str:
        context = self._format_context(retrieved)
        prompt = (
            "You are a RAG assistant. Answer only from the supplied context. "
            "If the answer is not in the context, say you cannot find it in the dataset. "
            "Keep the answer concise and include the source title.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}"
        )
        payload = {
            "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
            },
        }
        endpoint = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["response"].strip()

    def _generate_with_openai(self, question: str, retrieved: list[RetrievalResult]) -> str:
        context = self._format_context(retrieved)
        payload = {
            "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            "input": [
                {
                    "role": "system",
                    "content": (
                        "You answer only from the supplied context. If the answer is not in "
                        "the context, say you cannot find it in the dataset. Include the "
                        "source title in one short sentence."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nContext:\n{context}",
                },
            ],
            "temperature": 0,
        }

        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["output"][0]["content"][0]["text"].strip()
