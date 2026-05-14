from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv
from rag.pipeline import RagPipeline

load_dotenv()


DEFAULT_QUESTIONS = [
    "What does TitanQIO specialise in?",
    "How does TitanQIO use RAG?",
    "What technologies are commonly used?",
    "What are the main use cases of TitanQIO systems?",
    "Describe a possible business scenario where this system is used.",
]


def print_response(response, show_retrieval: bool) -> None:
    print(f"\nQuestion: {response.question}")
    if show_retrieval:
        print("Retrieved context:")
        for item in response.retrieved:
            print(f"  - {item.chunk.title} (score={item.score:.3f})")
            print(f"    {item.chunk.text}")
    print(f"Answer: {response.answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TitanQIO RAG assessment demo")
    parser.add_argument("--dataset", default="data/titanqio_dataset.json")
    parser.add_argument("--question", help="Ask a single natural-language question")
    parser.add_argument("--demo", action="store_true", help="Run all required assessment queries")
    parser.add_argument("--show-retrieval", action="store_true", help="Print retrieved chunks before answering")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()

    pipeline = RagPipeline(Path(args.dataset), top_k=args.top_k)
    pipeline.ingest()
    print(f"Loaded and indexed dataset: {args.dataset}")

    questions = DEFAULT_QUESTIONS if args.demo or not args.question else [args.question]
    for question in questions:
        print_response(pipeline.ask(question), show_retrieval=args.show_retrieval)


if __name__ == "__main__":
    main()
