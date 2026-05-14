# TitanQIO RAG Assistant: Design Document

## Objective

The assistant answers natural-language questions using only the mandatory TitanQIO dataset. It demonstrates the core RAG pattern: ingest data, create embeddings, retrieve relevant context through vector search, and generate a grounded answer.

## Architecture

The pipeline has five stages:

1. Dataset ingestion: `rag/data_loader.py` loads the supplied JSON file exactly as provided.
2. Chunking: each source record is treated as one chunk because the records are short and already semantically focused.
3. Embedding: `rag/embeddings.py` converts each chunk into a normalized hashed vector.
4. Vector search: `rag/vector_store.py` ranks chunks by cosine similarity to the query vector.
5. Generation: `rag/generator.py` produces an answer using only the retrieved chunks and includes the source title.

For the assessment environment, the embedding model is local and deterministic so the project runs without dependency installation or cloud credentials. In a production environment, the embedding model would be replaced with Azure OpenAI or OpenAI embedding APIs and the vector index would be moved to a managed vector database.

## Tools Chosen

- Python 3 for readability and quick assessment execution.
- JSON for the fixed backend dataset.
- Deterministic hashed embeddings for a dependency-free local demo.
- In-memory vector store for transparent retrieval behavior.
- Optional Ollama call for local LLM-backed generation when `OLLAMA_MODEL` is set.
- Optional OpenAI Responses API call for hosted LLM-backed generation when an API key is available.

## Grounding and Hallucination Controls

The assistant reduces hallucinations by:

- Retrieving context before generating an answer.
- Passing only retrieved context into the generator.
- Including the source title in each answer.
- Returning a refusal message when no retrieved context has a positive similarity score.
- Using retrieved context only in the optional Ollama generation prompt.
- Using temperature `0` when the optional OpenAI generation path is enabled.

The included test suite checks both required query retrieval and the refusal path for an out-of-dataset question.

## Required Query Coverage

The demo command runs all required assessment queries:

- What does TitanQIO specialise in?
- How does TitanQIO use RAG?
- What technologies are commonly used?
- What are the main use cases of TitanQIO systems?
- Describe a possible business scenario where this system is used.

Each answer prints the retrieved source chunk first when `--show-retrieval` is used, making it clear how the final answer is grounded.

## Limitations

- The local embedding model is not semantically equivalent to a production neural embedding model.
- The in-memory vector store is suitable for the five-record assessment dataset, not large enterprise corpora.
- The offline generator is intentionally conservative and extractive; a hosted LLM provides more fluent synthesis.
- There is no authentication, rate limiting, observability, or persistent storage because this is a technical assessment prototype.

## Production Improvements

For production, I would add:

- Azure OpenAI or OpenAI embeddings with versioned embedding configuration.
- A managed vector database such as Azure AI Search, Pinecone, Weaviate, or pgvector.
- Token-based chunking with overlap for long documents.
- Access control and document-level permissions.
- Evaluation datasets for retrieval quality and answer faithfulness.
- Monitoring for latency, retrieval misses, hallucination risk, and user feedback.
- Containerized deployment, CI tests, secrets management, and structured logging.
