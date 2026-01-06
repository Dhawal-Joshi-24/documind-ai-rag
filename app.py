import os
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import streamlit as st
import faiss
from dotenv import load_dotenv
from google import genai

from src.ingest import chunk_pages, Chunk

# ---------- Config ----------
load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY", "")
EMBEDDING_MODEL = "text-embedding-004"
CHAT_MODEL = "gemini-2.0-flash"

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw_pdfs"
INDEX_DIR = DATA_DIR / "index"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.jsonl"


# ---------- Helpers ----------
def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def gemini_embed(text: str) -> List[float]:
    client = genai.Client(api_key=API_KEY)
    resp = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
    return resp.embeddings[0].values


def build_index(pdf_paths: List[Path], chunk_size=1200, chunk_overlap=200):
    ensure_dirs()

    # Collect chunks across PDFs
    all_chunks: List[Chunk] = []
    for p in pdf_paths:
        chunks = chunk_pages(p, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        all_chunks.extend(chunks)

    st.write(f"Total chunks: **{len(all_chunks)}**")

    # Embed
    vectors = []
    rows = []
    total = len(all_chunks)

    progress = st.progress(0)
    status = st.empty()

    client = genai.Client(api_key=API_KEY)

    for i, c in enumerate(all_chunks, start=1):
        resp = client.models.embed_content(model=EMBEDDING_MODEL, contents=c.text)
        vec = resp.embeddings[0].values
        vectors.append(vec)

        rows.append({
            "metadata": c.metadata,
            "text": c.text
        })

        if i % 10 == 0 or i == total:
            progress.progress(int(i / total * 100))
            status.write(f"Embedded {i}/{total} chunks")

    embeddings = np.array(vectors, dtype="float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    st.success("Index built and saved successfully ✅")


def load_index_and_rows():
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    rows = []
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return index, rows


def retrieve(question: str, top_k: int = 6):
    index, rows = load_index_and_rows()

    client = genai.Client(api_key=API_KEY)
    q = client.models.embed_content(model=EMBEDDING_MODEL, contents=question)
    q_vec = np.array([q.embeddings[0].values], dtype="float32")

    D, I = index.search(q_vec, top_k)

    results = []
    for rank, idx in enumerate(I[0], start=1):
        row = rows[int(idx)]
        results.append({
            "rank": rank,
            "distance": float(D[0][rank-1]),
            "metadata": row["metadata"],
            "text": row["text"],
        })
    return results


def make_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    blocks = []
    for c in contexts:
        m = c["metadata"]
        tag = f"[SOURCE: {m.get('source')} | page {m.get('page')} | {m.get('chunk_id')}]"
        blocks.append(f"{tag}\n{c['text']}")
    context_text = "\n\n---\n\n".join(blocks)

    return f"""
You are an assistant answering questions ONLY using the provided document context.
If the answer is not present in the context, say: "I don't have enough information in the uploaded documents."

Rules:
- Use only the context below. Do not invent facts.
- Answer in 3 parts:
  1) Answer (2–4 lines)
  2) Evidence (1–2 short quotes from context, max 20 words each)
  3) Citations (list source + page for each quote)

QUESTION:
{question}

CONTEXT:
{context_text}
""".strip()


def ask(question: str, top_k: int = 6):
    contexts = retrieve(question, top_k=top_k)
    prompt = make_prompt(question, contexts)

    client = genai.Client(api_key=API_KEY)
    resp = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return resp.text, contexts


# ---------- UI ----------
st.set_page_config(page_title="DocuMind AI (RAG)", layout="wide")
st.title("📄 DocuMind AI — Document Q&A (RAG)")

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to .env")
    st.stop()

ensure_dirs()

with st.sidebar:
    st.header("Setup")
    uploads = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

    chunk_size = st.slider("Chunk size", 800, 2000, 1200, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 200, step=50)
    top_k = st.slider("Top K retrieval", 3, 12, 6)

    if st.button("Build / Rebuild Index", type="primary"):
        if not uploads:
            st.warning("Please upload at least one PDF.")
        else:
            # Save uploads
            pdf_paths = []
            for up in uploads:
                save_path = RAW_DIR / up.name
                save_path.write_bytes(up.getvalue())
                pdf_paths.append(save_path)

            # Clear old index
            if FAISS_INDEX_PATH.exists():
                FAISS_INDEX_PATH.unlink()
            if METADATA_PATH.exists():
                METADATA_PATH.unlink()

            build_index(pdf_paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

st.subheader("Ask a question")
question = st.text_input("Enter your question", value="Who is the narrator at the beginning of the story?")

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Ask", type="secondary"):
        if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
            st.warning("Please build the index first from the sidebar.")
        else:
            answer_text, ctxs = ask(question, top_k=top_k)
            st.markdown("### ✅ Answer")
            st.write(answer_text)

with col2:
    st.markdown("### 🔎 Retrieved context (debug)")
    if FAISS_INDEX_PATH.exists() and METADATA_PATH.exists():
        try:
            ctxs = retrieve(question, top_k=top_k)
            for c in ctxs:
                m = c["metadata"]
                with st.expander(f"{m.get('source')} | page {m.get('page')} | {m.get('chunk_id')}"):
                    st.write(c["text"])
        except Exception as e:
            st.error(str(e))
