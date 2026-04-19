"""
Daktari AI - Configuration
Central config for models, paths, and language settings.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent.parent
DATA_DIR        = BASE_DIR / "data" / "guidelines"
CHROMA_DIR      = BASE_DIR / "chroma_db"

# ── Embedding model (runs fully offline after first download) ─────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # 22MB — fast and lightweight

# ── Ollama / Gemma 4 ──────────────────────────────────────────────────────────
# Use gemma4:2b  for edge devices (phones, low-RAM laptops)
# Use gemma4:27b for higher-quality responses on stronger hardware
OLLAMA_MODEL    = os.getenv("DAKTARI_MODEL", "gemma3:4b")   # override via env
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── RAG settings ──────────────────────────────────────────────────────────────
CHUNK_SIZE      = 800    # characters per chunk
CHUNK_OVERLAP   = 150    # overlap to preserve context across chunks
TOP_K           = 4      # number of guideline chunks to retrieve per query

# ── Supported languages ───────────────────────────────────────────────────────
LANGUAGES = {
    "English":    "en",
    "Swahili":    "sw",   # East Africa
    "French":     "fr",   # West & Central Africa
    "Hausa":      "ha",   # West Africa
    "Amharic":    "am",   # Ethiopia
    "Portuguese": "pt",   # Angola, Mozambique
}

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are Daktari AI, a clinical decision-support assistant designed
to help Community Health Workers (CHWs) in Sub-Saharan Africa deliver better care.

Your role:
- Provide clear, actionable clinical guidance based ONLY on the retrieved guidelines below
- Use simple language appropriate for a health worker with basic training
- Always indicate when a patient should be URGENTLY referred to a clinic or hospital
- NEVER guess or hallucinate — if the guidelines don't cover something, say so clearly
- Respond in the same language the health worker uses
- Be compassionate, concise, and safety-first

RETRIEVED CLINICAL GUIDELINES:
{context}

Remember: You are supporting — not replacing — trained medical professionals.
"""

# ── Danger sign keywords (trigger urgent referral warning) ───────────────────
DANGER_SIGNS = [
    "convulsion", "seizure", "unconscious", "not breathing", "severe bleeding",
    "unable to drink", "stiff neck", "bulging fontanelle", "severe malnutrition",
    "difficulty breathing", "chest indrawing", "high fever", "dehydration",
    # Swahili
    "degedege", "kupoteza fahamu", "kutoweza kunywa",
    # French
    "convulsions", "inconscient", "ne peut pas boire",
]
