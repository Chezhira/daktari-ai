"""
Daktari AI - RAG Query Pipeline
────────────────────────────────
Handles: query → embed → retrieve from ChromaDB → prompt Gemma 4 → response

Supports:
  - Text queries in any supported language
  - Optional image input (multimodal via Gemma 4 vision)
  - Source citations from retrieved guideline chunks
  - Danger sign detection for urgent referral alerts
"""

import sys
import base64
import re
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHROMA_DIR, EMBEDDING_MODEL,
    TOP_K, SYSTEM_PROMPT, DANGER_SIGNS
)


# ── Vector store loader ───────────────────────────────────────────────────────

def load_vectorstore():
    """Load the existing ChromaDB vector store."""
    from langchain_chroma import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings

    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        raise FileNotFoundError(
            f"No vector store found at {CHROMA_DIR}.\n"
            "Run: python src/ingest.py --download"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name="daktari_guidelines",
    )


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_context(vectorstore, query: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """
    Retrieve the top-k most relevant guideline chunks for a query.
    Returns (formatted_context_string, list_of_source_metadata).
    """
    results = vectorstore.similarity_search_with_score(query, k=k)

    context_parts = []
    sources = []

    for i, (doc, score) in enumerate(results, 1):
        context_parts.append(
            f"[Guideline {i} | Source: {doc.metadata.get('source','?')} "
            f"p.{doc.metadata.get('page','?')}]\n{doc.page_content}"
        )
        sources.append({
            "rank":    i,
            "source":  doc.metadata.get("source", "Unknown"),
            "page":    doc.metadata.get("page", "?"),
            "score":   round(float(score), 3),
            "excerpt": doc.page_content[:200] + "…",
        })

    return "\n\n---\n\n".join(context_parts), sources


# ── Danger sign detection ─────────────────────────────────────────────────────

def check_danger_signs(text: str) -> bool:
    """Return True if the query or response contains danger sign keywords."""
    text_lower = text.lower()
    return any(sign in text_lower for sign in DANGER_SIGNS)


# ── Image encoding ────────────────────────────────────────────────────────────

def encode_image(image_path: str) -> str:
    """Encode image as base64 string for Ollama multimodal input."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ── Core query function ───────────────────────────────────────────────────────

def query_daktari(
    question: str,
    vectorstore,
    image_path: Optional[str] = None,
    language: str = "English",
    chat_history: Optional[list] = None,
) -> dict:
    """
    Main entry point for querying Daktari AI.

    Args:
        question:     The health worker's question or symptom description
        vectorstore:  Loaded ChromaDB vector store
        image_path:   Optional path to a patient photo (wound, rash, eye, etc.)
        language:     Response language (English, Swahili, French, Hausa, etc.)
        chat_history: List of prior (user, assistant) message tuples

    Returns:
        {
          "answer":       str,
          "sources":      list[dict],
          "urgent":       bool,   # True if danger signs detected
          "language":     str,
        }
    """
    def hold():
        return dict(answer="No verified response available. Refer for clinical review.",
                    sources=[], urgent=True, language=language, review_required=True)

    if not question.strip() or check_danger_signs(question):
        return hold()
    try:
        context, sources = retrieve_context(vectorstore, question)
    except Exception:
        return hold()
    if not context.strip() or not sources or any(
        str(s.get("source") or "").strip().lower() in {"", "unknown", "?"}
        or not s["excerpt"].rstrip("…").strip() for s in sources
    ):
        return hold()

    # 2. Build system prompt with retrieved context
    system = SYSTEM_PROMPT.format(context=context)

    # Add language instruction
    if language != "English":
        system += f"\n\nIMPORTANT: Respond entirely in {language}."

    # 3. Build message list
    messages = [{"role": "system", "content": system}]

    # Add chat history (last 6 turns to stay within context window)
    if chat_history:
        for user_msg, assistant_msg in chat_history[-6:]:
            messages.append({"role": "user",      "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})

    # 4. Compose user message (text + optional image)
    if image_path:
        image_b64 = encode_image(image_path)
        user_content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
            },
            {
                "type": "text",
                "text": (
                    f"The health worker has sent a patient photo. "
                    f"Please analyse the image AND answer this question: {question}"
                ),
            },
        ]
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": question})

    # 5. Call Gemma 4 via the auto-detected backend (Kaggle or local Ollama)
    try:
        from src.llm import get_llm
        answer = get_llm().chat(messages, temperature=0.2, max_new_tokens=1024)
    except Exception:
        return hold()
    if not isinstance(answer, str) or not answer.strip() or check_danger_signs(answer):
        return hold()

    # 6. Check for danger signs in both question and answer
    urgent = check_danger_signs(question) or check_danger_signs(answer)

    return {
        "answer":   "Draft for clinical review only. " + answer,
        "review_required": True,
        "sources":  sources,
        "urgent":   urgent,
        "language": language,
    }


# ── CLI test mode ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🏥 Daktari AI — RAG Query Test")
    print("=" * 40)

    print("Loading vector store…")
    vs = load_vectorstore()

    test_questions = [
        "A 2-year-old child has had fever for 3 days and is breathing fast. What should I do?",
        "Mtoto wa miaka miwili ana homa na anapumua haraka. Nifanye nini?",  # Swahili
        "Une femme enceinte saigne beaucoup. Que faire?",                    # French
    ]

    for q in test_questions:
        print(f"\n❓ {q}")
        result = query_daktari(q, vs)
        print(f"💊 {result['answer'][:400]}…")
        if result["urgent"]:
            print("🚨 URGENT REFERRAL INDICATED")
        print(f"📚 Sources: {[s['source'] for s in result['sources']]}")
