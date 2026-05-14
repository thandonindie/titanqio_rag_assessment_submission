# TitanQIO Assessment Demo Script

## Recording Flow

1. Introduce the task: "This is a RAG assistant that answers questions using only the supplied TitanQIO JSON dataset."
2. Show `data/titanqio_dataset.json` and confirm it contains the mandatory five records.
3. Show `rag/data_loader.py`, `rag/embeddings.py`, `rag/vector_store.py`, and `rag/generator.py`.
4. Explain that ingestion loads JSON, chunking keeps one record per chunk, embeddings create normalized vectors, and retrieval uses cosine similarity.
5. Run:

```bash
python3 cli.py --demo --show-retrieval
```

6. Point out that the retrieved source is printed before each answer.
7. Run the tests:

```bash
python3 -m unittest discover -s tests
```

8. Explain hallucination prevention: retrieved-context-only generation, source titles, refusal behavior, and optional zero-temperature OpenAI generation.
9. Close with production improvements: managed embeddings, vector database, access control, monitoring, evaluation, and containerization.

## Short Voiceover

"The assistant starts by loading the mandatory JSON dataset. Because each item is already a focused paragraph, I keep each item as one chunk. The embedding model converts the title and content into a normalized vector, and the vector store compares the query vector with each document vector using cosine similarity. The generator receives only the retrieved chunks, so the answer is grounded in the dataset. If nothing relevant is retrieved, it refuses to answer instead of using outside knowledge. For production I would replace the local hashing embedding model with Azure OpenAI or OpenAI embeddings and use a managed vector database with authentication, monitoring, and evaluation."
