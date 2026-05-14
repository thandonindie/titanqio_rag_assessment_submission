# TitanQIO AI Engineer Technical Assessment

This repository contains a small Retrieval-Augmented Generation assistant for the mandatory TitanQIO dummy backend dataset.

## What It Demonstrates

- Loads the supplied JSON dataset from `data/titanqio_dataset.json`.
- Chunks each source record into a retrievable knowledge unit.
- Creates deterministic local embeddings with a hashed vector model.
- Stores vectors in an in-memory vector index.
- Retrieves the most relevant context with cosine similarity.
- Generates grounded natural-language answers from retrieved context.
- Refuses to answer when the dataset does not contain enough evidence.
- Optionally uses Ollama for local LLM generation when `OLLAMA_MODEL` is set.
- Optionally uses the OpenAI Responses API for LLM generation when `OPENAI_API_KEY` is set.

## Quick Start

```bash
python3 cli.py --demo --show-retrieval
```

## Streamlit Chatbot UI

Install Streamlit:

```bash
python3 -m pip install -r requirements.txt
```

Run the chatbot:

```bash
python3 -m streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints, usually `http://localhost:8501`.

Ask one custom question:

```bash
python3 cli.py --question "What technologies are commonly used?" --show-retrieval
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

## Optional Ollama Generation

Install and start Ollama, then pull a model:

```bash
ollama pull llama3.2
```

In another terminal, enable Ollama generation:

```bash
export OLLAMA_MODEL="llama3.2"
python3 -m streamlit run streamlit_app.py
```

For the CLI demo:

```bash
export OLLAMA_MODEL="llama3.2"
python3 cli.py --demo --show-retrieval
```

By default the app calls `http://localhost:11434/api/generate`. To use a different Ollama endpoint:

```bash
export OLLAMA_URL="http://localhost:11434/api/generate"
```

If Ollama is not running, the app falls back to the local grounded generator so the demo still works.

## Optional OpenAI Generation

The project is dependency-free for the demo. If an API key is available, the generator will call OpenAI directly through the HTTPS API:

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4.1-mini"
python3 cli.py --demo --show-retrieval
```

If the API call fails or no key is present, the local grounded generator is used so the assessment can still be demonstrated reliably.

## Project Structure

```text
data/titanqio_dataset.json  Mandatory assessment dataset
rag/data_loader.py          JSON loading and chunk preparation
rag/embeddings.py           Local deterministic embedding model
rag/vector_store.py         In-memory vector index and cosine retrieval
rag/generator.py            Grounded answer generation
rag/pipeline.py             End-to-end RAG orchestration
cli.py                      Demo and query interface
streamlit_app.py            Browser-based chatbot UI
tests/test_rag_pipeline.py  Retrieval and grounding tests
docs/design_document.md     Short design document for submission
docs/demo_script.md         Recording script and demo checklist
```
