"""
Daktari AI - Gradio Web Interface
───────────────────────────────────
Multilingual, multimodal clinical decision support for Community Health Workers.

Run:  python src/app.py
      python src/app.py --share      # public Gradio link (for demos)
      python src/app.py --port 7860
"""

import sys
import argparse
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
from src.config import LANGUAGES
from src.rag import load_vectorstore, query_daktari

# ── Load vector store once at startup ─────────────────────────────────────────
print("🏥 Starting Daktari AI…")
try:
    VECTORSTORE = load_vectorstore()
    print("✅ Vector store loaded successfully.")
    VS_READY = True
except FileNotFoundError as e:
    print(f"⚠️  {e}")
    VECTORSTORE = None
    VS_READY = False


# ── Chat handler ──────────────────────────────────────────────────────────────

def chat(
    message: str,
    history: list,
    language: str,
    image,
) -> tuple[str, list]:
    """Process a CHW message and return Daktari AI's response."""

    if not message.strip() and image is None:
        return "", history

    if not VS_READY or VECTORSTORE is None:
        error = (
            "⚠️ Knowledge base not loaded.\n\n"
            "Please run the ingestion pipeline first:\n"
            "```\npython src/ingest.py --download\n```"
        )
        history.append((message, error))
        return "", history

    # Save uploaded image to temp file if provided
    image_path = None
    if image is not None:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            if hasattr(image, "save"):
                image.save(tmp.name)
            else:
                import shutil
                shutil.copy(str(image), tmp.name)
            image_path = tmp.name

    # Convert Gradio history format to our tuple format
    chat_history = [(h[0], h[1]) for h in history if h[0] and h[1]]

    try:
        result = query_daktari(
            question=message,
            vectorstore=VECTORSTORE,
            image_path=image_path,
            language=language,
            chat_history=chat_history,
        )

        answer = result["answer"]

        # Prepend urgent referral warning if danger signs detected
        if result["urgent"]:
            answer = (
                "🚨 **URGENT — REFER TO CLINIC IMMEDIATELY**\n\n"
                + answer
                + "\n\n---\n_⚠️ Danger signs detected. Do not delay referral._"
            )

        # Append source citations
        if result["sources"]:
            citations = "\n\n---\n📚 **Sources (from clinical guidelines):**\n"
            for s in result["sources"]:
                citations += f"- {s['source']} — page {s['page']}\n"
            answer += citations

        history.append((message, answer))

    except Exception as e:
        error_msg = f"❌ Error: {str(e)}\n\nMake sure Ollama is running: `ollama serve`"
        history.append((message, error_msg))

    return "", history


# ── Example scenarios for demo ────────────────────────────────────────────────

EXAMPLES = [
    ["A 2-year-old child has had fever for 3 days, is breathing fast, and has a stiff neck. What should I do?", "English"],
    ["Mtoto wa miaka 3 ana kuhara na kutapika, hajaweza kunywa maji. Nifanye nini?", "Swahili"],
    ["Une femme enceinte de 8 mois a des saignements vaginaux abondants. Que faire?", "French"],
    ["Yaro dan shekara 1 yana da zazzabi mai zafi tun kwana biyu. Yaya zan taimaka?", "Hausa"],
    ["A mother says her newborn baby is not breastfeeding and is very yellow. What are the danger signs?", "English"],
    ["Mtu mzima ana kifua kikuu na anaanza dawa. Nifanye nini kwa athari za dawa?", "Swahili"],
]


# ── Build Gradio UI ───────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:

    STATUS = "✅ Knowledge base ready" if VS_READY else "⚠️ Knowledge base not loaded — run ingest.py first"

    with gr.Blocks(
        title="Daktari AI",
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="blue",
            font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
        ),
        css="""
        .urgent-banner { background: #fee2e2; border-left: 4px solid #dc2626; padding: 12px; }
        .source-box { font-size: 0.85rem; color: #555; }
        #header-logo { text-align: center; padding: 20px 0 10px 0; }
        .status-ok  { color: #16a34a; font-weight: 600; }
        .status-err { color: #dc2626; font-weight: 600; }
        """,
    ) as demo:

        # ── Header ────────────────────────────────────────────────────────────
        with gr.Row(elem_id="header-logo"):
            gr.HTML("""
            <div style="text-align:center">
              <h1 style="font-size:2.2rem;margin:0">🏥 Daktari AI</h1>
              <p style="color:#555;font-size:1.05rem;margin:4px 0">
                Clinical Decision Support for Community Health Workers across Africa
              </p>
              <p style="font-size:0.85rem;color:#888">
                Powered by <strong>Gemma 4</strong> + RAG over WHO & MSF Clinical Guidelines
              </p>
            </div>
            """)

        # ── Status bar ────────────────────────────────────────────────────────
        status_cls = "status-ok" if VS_READY else "status-err"
        gr.HTML(f'<p class="{status_cls}" style="text-align:center">{STATUS}</p>')

        with gr.Row():

            # ── Left panel: controls ──────────────────────────────────────────
            with gr.Column(scale=1, min_width=240):

                gr.Markdown("### ⚙️ Settings")

                language = gr.Dropdown(
                    choices=list(LANGUAGES.keys()),
                    value="English",
                    label="Language / Lugha / Langue",
                    info="Daktari AI will respond in this language",
                )

                image_input = gr.Image(
                    type="pil",
                    label="📷 Patient Photo (optional)",
                    sources=["upload", "webcam"],
                )

                gr.Markdown("""
                **Supported conditions for image analysis:**
                - Skin rashes & wounds
                - Eye conditions
                - Child malnutrition signs
                - Jaundice (skin yellowing)
                - Oedema / swelling
                """)

                gr.Markdown("""
                ---
                ### ℹ️ About
                Daktari AI gives grounded clinical guidance based solely on
                **WHO IMCI**, **MSF Clinical Guidelines**, and
                **WHO Maternal & Newborn** care protocols.

                _Not a replacement for medical professionals._
                """)

            # ── Right panel: chat ─────────────────────────────────────────────
            with gr.Column(scale=3):

                chatbot = gr.Chatbot(
                    label="Daktari AI Chat",
                    height=520,
                    bubble_full_width=False,
                    show_copy_button=True,
                    avatar_images=(
                        "https://api.dicebear.com/7.x/personas/svg?seed=chw",
                        "https://api.dicebear.com/7.x/personas/svg?seed=daktari",
                    ),
                    render_markdown=True,
                )

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Describe symptoms, ask a clinical question, or upload a photo… (any language)",
                        label="Your message",
                        lines=2,
                        scale=5,
                    )
                    send_btn = gr.Button("Send 📤", variant="primary", scale=1)

                clear_btn = gr.Button("🗑️ Clear conversation", variant="secondary", size="sm")

                # ── Example scenarios ─────────────────────────────────────────
                gr.Markdown("#### 💡 Example scenarios")
                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[msg_box, language],
                    label="Click to try",
                )

        # ── Event wiring ──────────────────────────────────────────────────────
        send_btn.click(
            fn=chat,
            inputs=[msg_box, chatbot, language, image_input],
            outputs=[msg_box, chatbot],
        )
        msg_box.submit(
            fn=chat,
            inputs=[msg_box, chatbot, language, image_input],
            outputs=[msg_box, chatbot],
        )
        clear_btn.click(lambda: ([], None, ""), outputs=[chatbot, image_input, msg_box])

        # ── Footer ────────────────────────────────────────────────────────────
        gr.HTML("""
        <div style="text-align:center;padding:20px;color:#888;font-size:0.8rem">
          Built for the <strong>Gemma 4 Kaggle Competition</strong> |
          Gemma 4 (Google) + LangChain + ChromaDB + Gradio |
          Guidelines: WHO IMCI · MSF Clinical Guidelines · WHO Maternal & Newborn Care
        </div>
        """)

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Daktari AI — launch web interface")
    parser.add_argument("--share",  action="store_true", help="Create a public Gradio link")
    parser.add_argument("--port",   type=int, default=7860, help="Port (default: 7860)")
    parser.add_argument("--host",   type=str, default="0.0.0.0", help="Host (default: 0.0.0.0)")
    args = parser.parse_args()

    demo = build_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
