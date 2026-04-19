# 🏥 Daktari AI
### Clinical Decision Support for Community Health Workers across Africa
*Powered by Gemma 4 + RAG over WHO & MSF Clinical Guidelines*

---

## What is Daktari AI?

"Daktari" means *Doctor* in Swahili. Daktari AI is an offline-first, multilingual AI assistant built for **Community Health Workers (CHWs)** — the frontline volunteers who are often the only point of healthcare access for millions of people across Sub-Saharan Africa.

It uses **Gemma 4** (Google's open edge model) with **Retrieval-Augmented Generation (RAG)** over WHO and MSF clinical guidelines to provide:

- **Grounded clinical guidance** — answers backed by real medical literature, not hallucinations
- **Multilingual support** — English, Swahili, French, Hausa, Amharic, Portuguese
- **Multimodal image analysis** — CHWs can photograph wounds, rashes, or malnourished children
- **Offline-first operation** — runs on a cheap Android phone or laptop with no internet

---

## Architecture

```
[CHW types/speaks symptoms or uploads photo]
              ↓
     Gemma 4 Vision (multimodal)
              ↓
    Query → Embedding Model (all-MiniLM-L6-v2)
              ↓
    ChromaDB Vector Store
    ← WHO IMCI Guidelines
    ← MSF Clinical Guidelines
    ← WHO Maternal & Newborn Care
    ← WHO Malaria Treatment Guidelines
              ↓
    Retrieved context injected into Gemma 4 prompt
              ↓
    Response in CHW's language + source citations
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama
```bash
# Install Ollama: https://ollama.ai
ollama pull gemma3:4b        # lightweight (4B params — good for demo)
ollama pull gemma3:27b       # higher quality (requires ~16GB RAM)
ollama serve
```

### 3. Ingest clinical guidelines
```bash
# Downloads WHO/MSF PDFs and builds the ChromaDB vector store
python src/ingest.py --download
```

### 4. Launch Daktari AI
```bash
python src/app.py            # opens at http://localhost:7860
python src/app.py --share    # generates a public Gradio link for demos
```

---

## Running on Kaggle

```python
# Install dependencies
!pip install -q langchain langchain-community langchain-chroma chromadb \
              sentence-transformers pypdf pdfplumber gradio ollama

# Install Ollama in Kaggle environment
!curl -fsSL https://ollama.ai/install.sh | sh
!ollama pull gemma3:4b &    # run in background
!python src/ingest.py --download
!python src/app.py --share  # generates public link
```

---

## Demo Scenarios

| Language | Scenario |
|---|---|
| English | *"A 2-year-old has fever for 3 days and a stiff neck. What should I do?"* |
| Swahili | *"Mtoto ana kuhara na kutapika. Nifanye nini?"* |
| French | *"Une femme enceinte saigne beaucoup. Que faire?"* |
| Hausa | *"Yaro yana da zazzabi mai zafi. Yaya zan taimaka?"* |

---

## Knowledge Base

| Document | Source | Coverage |
|---|---|---|
| WHO IMCI Chart Booklet | WHO | Child illness — malaria, pneumonia, diarrhoea, malnutrition |
| MSF Clinical Guidelines | MSF | Adult & paediatric — broad clinical reference |
| WHO Pregnancy & Newborn | WHO | Maternal health, danger signs, newborn care |
| WHO Malaria Treatment | WHO | Malaria diagnosis and treatment protocols |

All documents are open-access and freely available.

---

## Tech Stack

| Component | Technology |
|---|---|
| Language Model | Gemma 4 (E4B / 27B) via Ollama |
| RAG Framework | LangChain |
| Vector Store | ChromaDB (offline) |
| Embeddings | sentence-transformers / all-MiniLM-L6-v2 |
| PDF Processing | pdfplumber |
| UI | Gradio |
| Language | Python 3.10+ |

---

## Competition Track

**Gemma 4 Kaggle Competition** — *Health & Sciences* track (also relevant to Digital Equity & Global Resilience)

Uses Gemma 4's distinctive capabilities:
- **Edge deployment** (E2B/E4B models) — runs offline on low-cost devices
- **Multilingual** — native support for African lingua francas
- **Multimodal** — vision capabilities for patient image analysis

---

## Ethical Considerations

- Daktari AI is a **decision-support tool**, not a diagnostic system
- All responses cite their source guidelines for transparency
- Danger sign detection triggers urgent referral warnings
- The system explicitly declines to answer questions outside the guideline scope
- Designed to **augment**, not replace, trained health professionals

---

*Built for the Gemma 4 Kaggle Competition | Zahid Murira*
