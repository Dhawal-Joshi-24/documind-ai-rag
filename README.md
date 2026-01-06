# DocuMind AI — Document Q&A using RAG (Gemini + FAISS)

DocuMind AI is an Applied AI project that enables question-answering over PDF documents using Retrieval Augmented Generation (RAG).  
It chunks PDFs with page-level metadata, creates embeddings using Gemini, stores vectors in FAISS, retrieves top relevant chunks, and generates grounded answers with evidence and citations.

## Features
- Upload one or more PDFs
- Chunking with page-level metadata (source + page)
- Embeddings using Gemini (`text-embedding-004`)
- Vector search using FAISS
- Grounded answers using Gemini (`gemini-2.0-flash`)
- Evidence quotes + citations (source + page)
- Streamlit UI for demo

## Tech Stack
- Python, Streamlit
- Google GenAI SDK (`google-genai`)
- FAISS vector database
- PyPDF for PDF parsing

## Setup (Windows)
1. Create and activate venv
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
