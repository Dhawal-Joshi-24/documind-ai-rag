# src/embed_store.py
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai

from src.ingest import chunk_pages, Chunk

# --------- Paths ---------
PDF_PATH = Path("data/raw_pdfs/pg84-images.pdf")
INDEX_DIR = Path("data/index")
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.jsonl"

# --------- Gemini config ---------
EMBEDDING_MODEL = "text-embedding-004"  # widely used Google embedding model name


def ensure_dirs() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def gemini_embed_texts(texts: List[str], api_key: str) -> np.ndarray:
    """
    Embed texts using Gemini with progress logging.
    """
    client = genai.Client(api_key=api_key)
    vectors: List[List[float]] = []

    total = len(texts)
    for i, t in enumerate(texts, start=1):
        try:
            resp = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=t,
            )
            vectors.append(resp.embeddings[0].values)

            if i % 25 == 0 or i == total:
                print(f"Embedded {i}/{total} chunks")

        except KeyboardInterrupt:
            print("\nInterrupted by user. Returning embeddings done so far.")
            break

    return np.array(vectors, dtype="float32")



def build_and_save_index(chunks: List[Chunk], api_key: str) -> None:
    ensure_dirs()

    texts = [c.text for c in chunks]
    metas = [c.metadata for c in chunks]

    print(f"Embedding {len(texts)} chunks with Gemini model: {EMBEDDING_MODEL}")
    embeddings = gemini_embed_texts(texts, api_key)
    print("Embeddings shape:", embeddings.shape)

    # Create FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    # Save metadata (and text preview) aligned with FAISS vector order
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        for meta, text in zip(metas, texts):
            row = {
                "metadata": meta,
                # Keep full text (best for retrieval display); if you prefer smaller, store preview only
                "text": text,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved FAISS index to: {FAISS_INDEX_PATH}")
    print(f"Saved metadata to:   {METADATA_PATH}")


def load_index_and_metadata() -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    rows: List[Dict[str, Any]] = []
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return index, rows


def search(query: str, api_key: str, top_k: int = 5) -> None:
    # Load
    index, rows = load_index_and_metadata()

    # Embed query
    client = genai.Client(api_key=api_key)
    q = client.models.embed_content(model=EMBEDDING_MODEL, contents=query)
    q_vec = np.array([q.embeddings[0].values], dtype="float32")

    # Search
    D, I = index.search(q_vec, top_k)

    print("\nQUERY:", query)
    print("Top matches:\n")
    for rank, idx in enumerate(I[0], start=1):
        row = rows[int(idx)]
        meta = row["metadata"]
        text = row["text"]

        print(f"{rank}) source={meta.get('source')} page={meta.get('page')} chunk_id={meta.get('chunk_id')}")
        print("   preview:", text[:250].replace("\n", " "), "...")
        print("   distance:", float(D[0][rank-1]))
        print()


if __name__ == "__main__":
    load_dotenv()
    api_key = os.environ["GEMINI_API_KEY"]

    # 1) Build index only if it doesn't exist
    if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
        chunks = chunk_pages(PDF_PATH)
        build_and_save_index(chunks, api_key)
    else:
        print("Index already exists. Skipping build.")

    # 2) Test search
    search("Who is Victor Frankenstein?", api_key, top_k=5)
