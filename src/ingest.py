"""
Daktari AI - RAG Ingestion Pipeline
────────────────────────────────────
Downloads WHO/MSF clinical PDFs, chunks them, embeds them,
and stores them in a local ChromaDB vector store.

Usage:
    python src/ingest.py                  # ingest all PDFs in data/guidelines/
    python src/ingest.py --download       # also download the default guideline PDFs first
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DATA_DIR, CHROMA_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
)

# ── Freely available clinical guideline PDFs ──────────────────────────────────
# All are open-access from WHO, MSF, or UNICEF
GUIDELINE_URLS = {
    # WHO IMCI — core CHW reference for child illness (covers malaria, pneumonia,
    # diarrhoea, malnutrition, fever) — English
    "who_imci_chart_booklet.pdf": (
        "https://iris.who.int/bitstream/handle/10665/43993/9789241597135_eng.pdf"
    ),
    # MSF Clinical Guidelines — broad adult + paediatric reference
    "msf_clinical_guidelines.pdf": (
        "https://medicalguidelines.msf.org/viewport/CG/english/msf-clinical-guidelines-26744189.pdf"
    ),
    # WHO Pregnancy, Childbirth & Newborn care guide for CHWs
    "who_maternal_newborn.pdf": (
        "https://iris.who.int/bitstream/handle/10665/43972/9789241595001_eng.pdf"
    ),
    # WHO malaria treatment guidelines
    "who_malaria_treatment.pdf": (
        "https://iris.who.int/bitstream/handle/10665/332828/9789240015791-eng.pdf"
    ),
}


def download_guidelines(dest_dir: Path) -> None:
    """Download guideline PDFs if not already present."""
    import requests
    dest_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in GUIDELINE_URLS.items():
        dest = dest_dir / filename
        if dest.exists():
            print(f"  ✓ Already downloaded: {filename}")
            continue
        print(f"  ↓ Downloading {filename} …")
        try:
            resp = requests.get(url, timeout=60, stream=True)
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"  ✓ Saved: {filename}")
        except Exception as e:
            print(f"  ✗ Failed to download {filename}: {e}")
            print(f"    Please download manually from: {url}")


def load_pdfs(pdf_dir: Path) -> list[dict]:
    """Load all PDFs from directory, return list of {text, metadata} dicts."""
    import pdfplumber

    docs = []
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"\n⚠️  No PDFs found in {pdf_dir}")
        print("   Run with --download to fetch guidelines, or place PDFs manually.")
        return docs

    print(f"\n📄 Loading {len(pdf_files)} PDF(s)…")
    for pdf_path in tqdm(pdf_files, desc="Reading PDFs"):
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text and len(text.strip()) > 50:
                        docs.append({
                            "text":     text.strip(),
                            "source":   pdf_path.name,
                            "page":     i + 1,
                        })
        except Exception as e:
            print(f"  ✗ Error reading {pdf_path.name}: {e}")

    print(f"  ✓ Extracted {len(docs)} pages of content")
    return docs


def chunk_documents(docs: list[dict]) -> list[dict]:
    """Split pages into overlapping chunks for better retrieval granularity."""
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc in docs:
        splits = splitter.split_text(doc["text"])
        for j, split in enumerate(splits):
            chunks.append({
                "text":     split,
                "source":   doc["source"],
                "page":     doc["page"],
                "chunk":    j,
            })

    print(f"  ✓ Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def build_vectorstore(chunks: list[dict]) -> None:
    """Embed chunks and persist to ChromaDB."""
    from langchain_chroma import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.schema import Document

    print(f"\n🧠 Loading embedding model: {EMBEDDING_MODEL} …")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"📦 Building ChromaDB vector store at: {CHROMA_DIR}")
    documents = [
        Document(
            page_content=c["text"],
            metadata={"source": c["source"], "page": c["page"], "chunk": c["chunk"]},
        )
        for c in chunks
    ]

    # Build in batches to show progress
    batch_size = 100
    batches = [documents[i:i+batch_size] for i in range(0, len(documents), batch_size)]

    vectorstore = None
    for i, batch in enumerate(tqdm(batches, desc="Embedding & indexing")):
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=str(CHROMA_DIR),
                collection_name="daktari_guidelines",
            )
        else:
            vectorstore.add_documents(batch)

    print(f"\n✅ Vector store ready — {len(documents)} chunks indexed.")
    print(f"   Stored at: {CHROMA_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Daktari AI — ingest clinical guidelines")
    parser.add_argument("--download", action="store_true",
                        help="Download WHO/MSF PDFs before ingesting")
    parser.add_argument("--pdf-dir", type=Path, default=DATA_DIR,
                        help=f"Directory containing PDFs (default: {DATA_DIR})")
    args = parser.parse_args()

    print("🏥 Daktari AI — RAG Ingestion Pipeline")
    print("=" * 45)

    if args.download:
        print("\n📥 Downloading clinical guidelines…")
        download_guidelines(args.pdf_dir)

    docs   = load_pdfs(args.pdf_dir)
    if not docs:
        sys.exit(1)

    chunks = chunk_documents(docs)
    build_vectorstore(chunks)

    print("\n🎉 Ingestion complete! Run `python src/app.py` to launch Daktari AI.")


if __name__ == "__main__":
    main()
