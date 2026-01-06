# src/ingest.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any]


def extract_pages(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Extract text page-by-page so we can keep PAGE NUMBER metadata.
    Returns list of dicts: {"page": int, "text": str}
    """
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # Basic cleanup
        text = text.replace("\x00", " ").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages



def chunk_pages(
    pdf_path: Path,
    chunk_size: int = 1200,
    chunk_overlap: int = 200
) -> List[Chunk]:
    """
    Split each PAGE into smaller chunks while keeping page metadata.
    """
    pages = extract_pages(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Chunk] = []
    chunk_counter = 0

    for p in pages:
        splits = splitter.split_text(p["text"])
        for s in splits:
            chunk_counter += 1
            all_chunks.append(
                Chunk(
                    text=s,
                    metadata={
                        "source": pdf_path.name,
                        "page": p["page"],
                        "chunk_id": f"{pdf_path.stem}-c{chunk_counter:05d}",
                    },
                )
            )

    return all_chunks


if __name__ == "__main__":
    # ---- CHANGE THIS PATH if your pdf name is different ----
    pdf_file = Path("data/raw_pdfs/pg84-images.pdf")

    chunks = chunk_pages(pdf_file)

    print(f"PDF: {pdf_file.name}")
    print(f"Total chunks: {len(chunks)}")
    print("---- Sample chunks ----")
    for c in chunks[:3]:
        print("\nMETADATA:", c.metadata)
        print("TEXT PREVIEW:", c.text[:400], "...")
