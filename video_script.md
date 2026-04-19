# 🎬 Daktari AI — Competition Video Script
**Target length:** 3 minutes | **~420 words of narration** (at ~140 words/min)

---

## Production Notes
- Record screen + voiceover. No face-cam needed.
- Use the live Gradio demo for all demo sections — real responses, not mockups.
- Background music: soft, understated. Silence is fine for the opening hook.
- Suggested tool: OBS (free) for screen recording + Audacity for audio, or Loom.

---

## SCRIPT

---

### 🎬 SCENE 1 — THE HOOK [0:00 – 0:25]

**[ON SCREEN]** Black screen. White text fades in, one line at a time:

> *"1 doctor for every 5,000 people."*
> *"No internet. No specialist to call."*
> *"Just one health worker — and her phone."*

**[NARRATION]**
> "Across Sub-Saharan Africa, millions of people's only access to healthcare is a Community Health Worker — a local volunteer with basic training, a worn pamphlet, and no one to call when a sick child gets worse. This is the last mile of global health. And it's where we built Daktari AI."

---

### 🎬 SCENE 2 — THE PROBLEM [0:25 – 0:50]

**[ON SCREEN]** Simple map of Africa highlighting CHW coverage regions. Then cut to a photo of a real community health worker in the field (use a Creative Commons image).

**[NARRATION]**
> "Community Health Workers handle malaria, pneumonia, malnutrition, and difficult births. But they do it largely alone — without the clinical references, decision support, or expert guidance that can mean the difference between life and death. We asked: what if Gemma 4 could change that?"

---

### 🎬 SCENE 3 — INTRODUCING DAKTARI AI [0:50 – 1:05]

**[ON SCREEN]** Daktari AI Gradio interface loads on screen. Show the clean UI — chat panel, language selector, image upload.

**[NARRATION]**
> "Daktari AI is a multilingual, multimodal clinical assistant — powered by Gemma 4 and grounded in WHO and MSF clinical guidelines. It works offline, on cheap Android devices, in six African languages. Let me show you what that looks like."

---

### 🎬 SCENE 4 — LIVE DEMO PART 1: ENGLISH [1:05 – 1:30]

**[ON SCREEN]** Type the following into the chat box slowly so viewers can read it:

> *"A 2-year-old child has had fever for 3 days and is now breathing very fast. What should I do?"*

Hit send. Show the response appearing. Highlight:
- The structured clinical guidance
- The 🚨 urgent referral warning at the top
- The source citations at the bottom (WHO IMCI, page number)

**[NARRATION]**
> "A child with fever and fast breathing — classic danger signs. Daktari AI retrieves the most relevant chunks from the WHO IMCI guidelines, feeds them into Gemma 4, and generates a grounded response. Notice it flags this as an urgent referral — and tells you exactly which guideline that recommendation comes from."

---

### 🎬 SCENE 5 — LIVE DEMO PART 2: SWAHILI [1:30 – 1:55]

**[ON SCREEN]** Switch language dropdown to **Swahili**. Type:

> *"Mtoto wa miaka 3 ana kuhara na kutapika, hajaweza kunywa maji. Nifanye nini?"*

Show the response — in Swahili — appearing.

**[NARRATION]**
> "Now in Swahili. A three-year-old with diarrhoea, vomiting, and unable to drink — severe dehydration. Daktari AI understands the question, retrieves the same WHO guidelines, and responds entirely in Swahili. No translation layer. Gemma 4 handles it natively."

---

### 🎬 SCENE 6 — LIVE DEMO PART 3: IMAGE [1:55 – 2:20]

**[ON SCREEN]** Switch language back to English. Upload a test image of a skin condition or wound (use a medical education Creative Commons image). Type:

> *"This child has had this rash for 2 days and also has fever. What could this be?"*

Show the multimodal response.

**[NARRATION]**
> "Gemma 4 is multimodal. A health worker can photograph a rash, a wound, or signs of malnutrition — and Daktari AI analyses the image alongside the clinical question. In the field, a camera is often the only diagnostic tool available. Now it's connected to a clinical brain."

---

### 🎬 SCENE 7 — HOW IT WORKS [2:20 – 2:45]

**[ON SCREEN]** Show the architecture diagram — a clean animated version or a static slide:

```
CHW's question + photo
        ↓
  Gemma 4 Vision
        ↓
  Embedding → ChromaDB
        ↓
  WHO / MSF Guidelines
        ↓
  Grounded response
  in CHW's language
```

**[NARRATION]**
> "Under the hood: the query is embedded, matched against a local ChromaDB vector store built from WHO and MSF guidelines, and the retrieved context is injected directly into Gemma 4's prompt. RAG means every answer is traceable to a real source — not a hallucination. And because it all runs locally, it works with zero internet connection."

---

### 🎬 SCENE 8 — CLOSE [2:45 – 3:00]

**[ON SCREEN]** Return to black. Text fades in:

> *"Daktari AI"*
> *"Built for Amina. Built for the last mile."*
> *"Gemma 4 · WHO Guidelines · Offline-first · 6 Languages"*

**[NARRATION]**
> "Daktari AI isn't built for the hospital. It's built for the village — for the health worker who shows up every day with nothing but her training and her phone. Gemma 4 makes that phone a clinical partner. Thank you."

---

## ⏱ Timing Summary

| Scene | Content | Time |
|---|---|---|
| 1 | Hook — text cards | 0:00 – 0:25 |
| 2 | The problem | 0:25 – 0:50 |
| 3 | Introducing Daktari AI | 0:50 – 1:05 |
| 4 | Demo — English query + referral | 1:05 – 1:30 |
| 5 | Demo — Swahili query | 1:30 – 1:55 |
| 6 | Demo — image upload | 1:55 – 2:20 |
| 7 | Architecture | 2:20 – 2:45 |
| 8 | Close | 2:45 – 3:00 |

**Total: 3:00 ✓**

---

## 📋 Before You Record — Checklist

- [ ] Kaggle notebook running with Gradio `share=True` link open
- [ ] Gradio UI loaded and responsive in browser
- [ ] Test all three demo queries in advance so you know responses look good
- [ ] Have a Creative Commons patient/CHW photo ready for the image demo
- [ ] Screen resolution set to 1920×1080 for crisp recording
- [ ] Microphone tested — no background noise
- [ ] Record in one take if possible; cut between scenes if needed
- [ ] Upload to YouTube as **Unlisted** (viewable by anyone with the link, required by competition rules)
