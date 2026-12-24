# Telecom Support RAG Assistant

A Retrieval-Augmented Generation (RAG) web assistant built with **FastAPI**, **ChromaDB**, and **Groq / Gemini** to answer questions from a telecom technical reference guide (`telecom_guide.pdf`).

## Key Features
- **Grounded Answers:** Uses a strict system prompt so the LLM answers only from retrieved PDF chunks and clearly declines out-of-scope questions.
- **Persistent Vector Store:** Automatically builds and persists a local ChromaDB database on first run.
- **Configurable Retrieval (`k`):** Tested `k = 2` vs. `k = 4` across factual, multi-part, and edge-case queries; `k = 4` resolved boundary-spanning retrieval misses (e.g., daily roaming bundle timezone and 5G Service Based Architecture) while keeping answers grounded.
- **Markdown UI:** Simple HTML/JS frontend using `marked.js` to render formatted answers alongside the retrieved source chunks.

## Project Structure
```text
Telecom-RAG-Assistant/
├── app.py              # FastAPI backend, PDF ingestion, ChromaDB & LLM pipeline
├── index.html          # Frontend UI with k selector and retrieved chunk viewer
├── telecom_guide.pdf   # Source telecom technical reference guide
├── requirements.txt    # Python dependencies
├── .env.example        # Template for API keys
└── .gitignore          # Excludes .env, .venv/, and chroma_db/