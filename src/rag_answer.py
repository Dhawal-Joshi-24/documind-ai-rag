# src/rag_answer.py
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai

# -------- Paths --------
INDEX_DIR = Path("data/index")
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.jsonl"

# -------- Models --------
EMBEDDING_MODEL = "text-embedding-004"
CHAT_MODEL = "gemini-2.0-flash"


def load_index_and_rows() -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    rows: List[Dict[str, Any]] = []
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return index, rows


def embed_query(query: str, api_key: str) -> np.ndarray:
    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(model=EMBEDDING_MODEL, contents=query)
    return np.array([resp.embeddings[0].values], dtype="float32")


def retrieve(query: str, api_key: str, top_k: int = 6) -> List[Dict[str, Any]]:
    index, rows = load_index_and_rows()
    q_vec = embed_query(query, api_key)

    D, I = index.search(q_vec, top_k)
    results: List[Dict[str, Any]] = []
    for rank, idx in enumerate(I[0], start=1):
        row = rows[int(idx)]
        results.append({
            "rank": rank,
            "distance": float(D[0][rank - 1]),
            "metadata": row["metadata"],
            "text": row["text"],
        })
    return results


def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    # We pass context snippets with explicit citation tags.
    context_blocks = []
    for c in contexts:
        meta = c["metadata"]
        tag = f"[SOURCE: {meta.get('source')} | page {meta.get('page')} | {meta.get('chunk_id')}]"
        context_blocks.append(f"{tag}\n{c['text']}")

    joined_context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
You are an assistant answering questions ONLY using the provided document context.
If the answer is not present in the context, say: "I don't have enough information in the uploaded documents."

Rules:
- Use only the context below. Do not invent facts.
- Answer in 3 parts:
  1) Answer (2–4 lines)
  2) Evidence (1–2 short quotes from context, max 20 words each)
  3) Citations (list source + page for each quote)
- If the answer is not present in the context, say: "I don't have enough information in the uploaded documents."


QUESTION:
{question}

CONTEXT:
{joined_context}
""".strip()
    return prompt


def answer(question: str, api_key: str, top_k: int = 6) -> None:
    contexts = retrieve(question, api_key, top_k=top_k)
    prompt = build_prompt(question, contexts)

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt
    )

    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("=" * 80)
    print(resp.text)

    print("\n" + "-" * 80)
    print("Retrieved sources (debug):")
    for c in contexts:
        m = c["metadata"]
        print(f"- {m.get('source')} page {m.get('page')} ({m.get('chunk_id')}) dist={c['distance']:.4f}")


if __name__ == "__main__":
    load_dotenv()
    api_key = os.environ["GEMINI_API_KEY"]

    # Try a few questions
    answer("Who is Victor Frankenstein?", api_key, top_k=6)
    answer("Who is the narrator at the beginning of the story?", api_key, top_k=6)
    answer("What warning does the story give about ambition or scientific pursuit?", api_key, top_k=8)
