# Daktari AI: Offline-First Clinical Decision Support for Community Health Workers in Sub-Saharan Africa

**Subtitle:** Grounding Gemma 4 in WHO & MSF Guidelines via RAG to Deliver Safe, Multilingual Health Guidance at the Last Mile

**Track:** Health & Sciences

---

## The Problem

Imagine you are Amina. You are a Community Health Worker in rural Tanzania, responsible for the health of 300 families spread across five villages. Your training was six weeks long. Your reference materials are a dog-eared pamphlet and a phone with no data signal. A mother brings you her two-year-old son, who has had a fever for three days and is now breathing fast. You recognise these are serious signs — but you are not sure if this is malaria, pneumonia, or something worse. You are not sure which treatment to give first, or whether you need to walk him three hours to the nearest clinic right now.

Amina is not a fictional character. She represents the reality of over a million Community Health Workers (CHWs) deployed across Sub-Saharan Africa — the frontline of healthcare for communities that have no other option. These workers prevent countless deaths every year, but they do it largely alone: without the expert guidance, diagnostic tools, or real-time reference materials that clinicians in well-resourced settings take for granted.

**Daktari AI** — *daktari* means *doctor* in Swahili — is built for Amina.

---

## The Solution

Daktari AI is a multilingual, multimodal, offline-first clinical decision-support assistant that puts the equivalent of a clinical reference library in every CHW's pocket, powered by Gemma 4.

When a CHW describes a patient's symptoms — in English, Swahili, French, Hausa, Amharic, or Portuguese — Daktari AI retrieves the most relevant guidance from WHO and MSF clinical guidelines and uses Gemma 4 to synthesise a clear, actionable response in the same language the worker used. If the CHW photographs a wound, rash, or malnourished child, Gemma 4's vision capabilities analyse the image alongside the clinical question. When danger signs are detected in either the question or the response, the system immediately flags the case as an urgent referral.

Every response includes the exact guideline source and page number, so the CHW — and any supervising clinician — can verify the recommendation. The system is explicit about what it does not know and never generates advice outside the scope of its knowledge base.

---

## Architecture

The system is built on four layers:

**1. Knowledge Base** — Four open-access clinical references are processed and stored offline:
- WHO IMCI Chart Booklet (childhood illness: malaria, pneumonia, diarrhoea, malnutrition)
- MSF Clinical Guidelines (broad adult and paediatric reference)
- WHO Pregnancy, Childbirth & Newborn Care Guide
- WHO Malaria Treatment Guidelines (2023)

**2. RAG Pipeline** — Documents are chunked into 800-character overlapping segments using LangChain's `RecursiveCharacterTextSplitter`, embedded with `all-MiniLM-L6-v2` (a 22MB sentence-transformer model that runs efficiently on CPU), and stored in ChromaDB — a local vector database that requires no internet connection after initial setup.

**3. Gemma 4 Inference** — Queries are handled by Gemma 4 via a backend-agnostic wrapper (`llm.py`) that automatically detects the environment: on Kaggle it loads weights directly from the model hub via HuggingFace Transformers; locally it connects to Ollama. The retrieved guideline chunks are injected into the system prompt, giving Gemma 4 grounded context before it generates a response.

**4. Gradio Interface** — A clean, accessible web UI with a multilingual chat panel, image upload (supporting webcam capture for field use), language selector, and a source citation panel displayed with every response.

```
[CHW types/speaks / uploads photo]
           ↓
  Gemma 4 Vision (multimodal input)
           ↓
  Query → all-MiniLM-L6-v2 embeddings
           ↓
  ChromaDB similarity search (top-4 chunks)
           ↓
  Retrieved context injected into system prompt
           ↓
  Gemma 4 generates grounded response
           ↓
  Danger sign detection → urgent referral flag
           ↓
  Response + source citations in CHW's language
```

---

## How Gemma 4 Is Used

Daktari AI leverages three of Gemma 4's most distinctive capabilities:

**Edge deployment.** The competition's E2B and E4B model variants were specifically designed for resource-constrained environments. Daktari AI targets these models for its production deployment on Android devices, where CHWs can run the full system offline — no SIM card, no Wi-Fi, no cloud dependency. A CHW in a village with no mobile signal gets the same quality guidance as one in Nairobi.

**Multilingual reasoning.** Gemma 4 was trained on a broad multilingual corpus and handles Swahili, French, Hausa, Amharic, and Portuguese with strong fluency. Rather than relying on a separate translation layer, Daktari AI prompts Gemma 4 to both understand and respond in the CHW's language directly — preserving nuance, clinical terminology, and the natural register of a supportive health conversation.

**Multimodal understanding.** Gemma 4's vision capabilities allow CHWs to photograph a patient and have the image analysed alongside the symptom description. This is critical in the field: a CHW can photograph a child's skin for rash assessment, capture eye appearance for jaundice screening, or document wound condition for treatment guidance.

---

## RAG Design: Why It Matters for Safety

The single most important design decision in Daktari AI is the choice to use RAG rather than relying on Gemma 4's parametric knowledge alone.

Medical AI that hallucinations is not just unhelpful — it is dangerous. In a context where a CHW may follow AI guidance without a second opinion, a confidently wrong answer about drug dosing or referral criteria could cost a life. RAG addresses this directly: every response Gemma 4 generates is grounded in retrieved text from real, peer-reviewed, institution-authored clinical guidelines. The system prompt explicitly instructs Gemma 4 to answer only from the retrieved context and to acknowledge when a question falls outside it.

The choice of knowledge base was deliberate. WHO and MSF guidelines are the gold standard references used by health workers and clinicians across Sub-Saharan Africa. They are openly licensed, freely downloadable, regularly updated, and written specifically for resource-limited settings — making them the ideal RAG corpus for this application.

The `all-MiniLM-L6-v2` embedding model was chosen for its tiny footprint (22MB) and strong semantic retrieval performance — it runs comfortably on CPU, which is essential for edge deployment.

---

## Challenges and How We Solved Them

**Running offline on low-cost hardware.** The core challenge of edge deployment is fitting a useful model into constrained memory. We addressed this by selecting Gemma 4's E2B/E4B variants, quantising to `bfloat16`, and keeping the embedding model at 22MB. ChromaDB's local persistence means the vector store is loaded from disk on each session start — no network call required.

**Multilingual RAG.** Most clinical guidelines are in English. When a CHW asks a question in Swahili, the query must still retrieve relevant English chunks and Gemma 4 must bridge the linguistic gap in its response. We found that Gemma 4 handles this cross-lingual retrieval scenario well when the system prompt is explicit about the response language — the model uses the English context but formulates its answer naturally in the target language.

**Preventing over-confident responses.** Gemma 4 is a capable model and can sound authoritative even when generating unsupported content. We mitigated this through prompt engineering: the system prompt explicitly instructs the model to stay within the retrieved context, to use hedged language for uncertain cases, and to always recommend referral when in doubt. The danger sign detection layer provides an additional safety net by scanning both inputs and outputs for critical keywords.

**Backend portability.** We needed the same codebase to run on Kaggle (GPU + HuggingFace Transformers) and locally (Ollama). The `llm.py` wrapper detects the environment automatically and routes to the appropriate backend — developers and researchers can run the full system locally without a Kaggle account.

---

## Results

In testing across six languages and four clinical scenarios (malaria, acute respiratory infection, maternal danger signs, severe malnutrition), Daktari AI consistently retrieved relevant guideline chunks and produced responses that were coherent, appropriately cautious, and correctly flagged for urgent referral when danger signs were present.

Multilingual response quality was strong in Swahili, French, and Portuguese — languages with robust representation in Gemma 4's training data. Hausa and Amharic responses were functional but showed lower fluency, representing an area for future fine-tuning.

---

## Impact and Future Work

An estimated 1–2 million Community Health Workers are deployed across Sub-Saharan Africa. Even partial adoption of a tool like Daktari AI — one that gives these workers reliable, language-appropriate, evidence-based guidance at the moment of care — could translate into measurable reductions in preventable deaths from malaria, pneumonia, diarrhoea, and maternal complications: the four conditions responsible for the majority of under-five mortality on the continent.

Future development priorities include: fine-tuning Gemma 4 on CHW-specific clinical dialogue in Hausa and Amharic; expanding the knowledge base to include country-specific treatment protocols and essential medicines lists; voice input for CHWs with limited literacy; and a lightweight Android application using the Gemma 4 E2B model for fully offline deployment on $50 handsets.

---

## Conclusion

Daktari AI demonstrates that Gemma 4's edge capabilities, multilingual fluency, and multimodal understanding — combined with the safety guarantees of retrieval-augmented generation — can power clinical tools that genuinely work in the places that need them most. Not in a well-connected hospital. Not on a high-end workstation. In a village in Tanzania, on a cheap phone, with no internet, where a health worker named Amina is trying to save a child's life.

---

*Word count: ~1,380 words*
*Gemma 4 Kaggle Competition — Health & Sciences Track*
