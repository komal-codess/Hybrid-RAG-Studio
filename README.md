# Hybrid RAG Studio

A local-first **Hybrid Retrieval-Augmented Generation (RAG)** studio combining dense semantic embeddings, sparse keyword retrieval, cross-encoder reranking, grounded answer generation, and automated claim verification—served through a FastAPI backend and an interactive Streamlit UI.

---

## Features

- **Multi-Format Document Ingestion:** Supports `.txt`, `.md`, `.pdf`, and `.html` files via modular loaders (`src/loaders.py`).
- **Smart Chunking & Indexing:** Configurable text chunking (`src/chunkers.py`), embedding generation (`src/embeddings.py`), and persistent vector storage with ChromaDB (`src/indexing.py`).
- **Hybrid Search & Reranking:** Combines dense vector similarity with lexical search and refines top candidates using a reranker (`src/reranker.py`).
- **Grounded Generation & Verification:** Generates answers using Google Gemini (with optional Groq fallback) (`src/generation.py`, `src/llm_utils.py`, `src/groq_utils.py`) and checks response faithfulness (`src/verification.py`).
- **Evaluation Suite & Notebooks:** Includes automated pipeline tests (`tests/test_pipeline.py`), benchmark datasets (`golden_dataset.json`), evaluation scripts (`src/eval.py`), and interactive experimentation (`notebooks/pro1.ipynb`).

---

## Project Structure

```text
Hybrid-RAG-Studio/
├── api.py                  # FastAPI backend server
├── app.py                  # Streamlit web interface
├── run.ps1                 # PowerShell startup script for backend & UI
├── requirements.txt        # Python dependencies
├── pytest.ini              # Pytest configuration
├── .env.example            # Environment variable template
├── src/
│   ├── loaders.py          # Document loaders (.txt, .md, .pdf, .html)
│   ├── chunkers.py         # Text splitting strategies
│   ├── embeddings.py       # Embedding model wrapper
│   ├── indexing.py         # Hybrid & ChromaDB index management
│   ├── reranker.py         # Candidate reranking
│   ├── generation.py       # LLM answer synthesis
│   ├── verification.py     # Grounding & hallucination checks
│   ├── pipeline.py         # End-to-end RAG orchestration
│   ├── eval.py             # Evaluation metrics & runner
│   ├── llm_utils.py        # Gemini API client helpers
│   └── groq_utils.py       # Groq API client helpers
├── data/
│   └── sample_docs/        # Sample text, Markdown, PDF, and HTML documents
├── notebooks/
│   └── pro1.ipynb          # Interactive exploration notebook
└── tests/
    ├── test_pipeline.py    # Unit & integration tests
    ├── golden_dataset.json # Evaluation Q&A pairs
    └── eval_results.json   # Recorded evaluation outputs
