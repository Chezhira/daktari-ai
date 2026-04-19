"""
Daktari AI - Backend-Agnostic LLM Wrapper
──────────────────────────────────────────
Auto-detects the environment and loads Gemma 4 appropriately:

  • Kaggle  → loads Gemma 4 weights from Kaggle model hub via HuggingFace Transformers
  • Local   → calls Gemma 4 via Ollama (must have `ollama serve` running)

Nothing in rag.py or app.py needs to change — just call `get_llm()` once at startup.
"""

import os
import sys
from pathlib import Path

# ── Environment detection ─────────────────────────────────────────────────────

def is_kaggle() -> bool:
    """Returns True when running inside a Kaggle notebook/kernel."""
    return (
        os.path.exists("/kaggle") or
        os.environ.get("KAGGLE_URL_BASE") is not None or
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None
    )


# ── Kaggle backend: HuggingFace Transformers ──────────────────────────────────

class TransformersBackend:
    """
    Loads Gemma 4 from Kaggle's model hub using HuggingFace Transformers.

    On Kaggle, after adding the Gemma 4 model to your notebook, the weights
    are available at a path like:
        /kaggle/input/gemma-4/transformers/gemma-4-it-2b/1

    Tip: Add Gemma 4 to your notebook via:
        Notebook → Add Data → Models → search "gemma 4" → add gemma-4-it-2b or 9b
    """

    # Candidate paths Kaggle uses for Gemma 4 model weights
    # (Kaggle may update these — check your notebook's /kaggle/input/ directory)
    KAGGLE_MODEL_PATHS = [
        "/kaggle/input/gemma-4/transformers/gemma-4-it-2b/1",
        "/kaggle/input/gemma-4/transformers/gemma-4-it-9b/1",
        "/kaggle/input/gemma4/transformers/gemma-4-it-2b/1",
        "/kaggle/input/gemma-4-2b-it/transformers/gemma-4-it-2b/1",
    ]

    def __init__(self, model_path: str | None = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

        # Find model path
        if model_path:
            resolved_path = model_path
        else:
            resolved_path = self._find_model_path()

        print(f"🤖 Loading Gemma 4 from: {resolved_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved_path,
            torch_dtype=torch.bfloat16,   # memory-efficient
            device_map="auto",             # uses GPU if available
        )

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
        )

        print(f"✅ Gemma 4 loaded on: {next(self.model.parameters()).device}")

    def _find_model_path(self) -> str:
        """Find the Gemma 4 model path in /kaggle/input/."""
        for path in self.KAGGLE_MODEL_PATHS:
            if Path(path).exists():
                return path

        # If none found, list what IS in /kaggle/input/ to help the user
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists():
            available = [p.name for p in kaggle_input.iterdir()]
            raise FileNotFoundError(
                f"Gemma 4 model not found in /kaggle/input/.\n"
                f"Available datasets/models: {available}\n\n"
                f"Add Gemma 4 to your notebook:\n"
                f"  Notebook → Add Data → Models → search 'gemma 4'"
            )
        raise FileNotFoundError("Not running on Kaggle and no model path specified.")

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_new_tokens: int = 1024,
    ) -> str:
        """Run a chat completion. Messages follow OpenAI-style format."""
        # Apply Gemma 4's chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        outputs = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=(temperature > 0),
            return_full_text=False,   # only return new tokens
        )

        return outputs[0]["generated_text"].strip()


# ── Local backend: Ollama ─────────────────────────────────────────────────────

class OllamaBackend:
    """
    Calls Gemma 4 via Ollama running locally.

    Setup:
        1. Install Ollama: https://ollama.ai
        2. ollama pull gemma3:4b      # or gemma3:27b for better quality
        3. ollama serve               # keep running in a terminal
    """

    def __init__(self, model: str | None = None, base_url: str | None = None):
        import ollama as _ollama

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from src.config import OLLAMA_MODEL, OLLAMA_BASE_URL

        self.model    = model    or OLLAMA_MODEL
        self.base_url = base_url or OLLAMA_BASE_URL
        self._client  = _ollama.Client(host=self.base_url)

        print(f"🤖 Using Ollama backend: {self.model} @ {self.base_url}")

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_new_tokens: int = 1024,
    ) -> str:
        response = self._client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": temperature, "num_predict": max_new_tokens},
        )
        return response["message"]["content"].strip()


# ── Factory ───────────────────────────────────────────────────────────────────

_LLM_INSTANCE = None   # singleton — load once, reuse everywhere

def get_llm(force_backend: str | None = None, **kwargs):
    """
    Returns the appropriate LLM backend (singleton).

    Args:
        force_backend: "transformers" | "ollama" | None (auto-detect)
        **kwargs:      Passed to the backend constructor

    Returns:
        TransformersBackend or OllamaBackend instance
    """
    global _LLM_INSTANCE

    if _LLM_INSTANCE is not None:
        return _LLM_INSTANCE

    backend = force_backend or os.environ.get("DAKTARI_BACKEND", "auto")

    if backend == "transformers" or (backend == "auto" and is_kaggle()):
        print("📍 Environment: Kaggle — loading Gemma 4 via HuggingFace Transformers")
        _LLM_INSTANCE = TransformersBackend(**kwargs)
    else:
        print("📍 Environment: Local — connecting to Ollama")
        _LLM_INSTANCE = OllamaBackend(**kwargs)

    return _LLM_INSTANCE


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    llm = get_llm()
    response = llm.chat([
        {"role": "system",  "content": "You are a helpful medical assistant."},
        {"role": "user",    "content": "What are the danger signs of malaria in children?"},
    ])
    print(response)
