# AskMyDocs India

**Patram Innovision Hackathon by BharatGen — submission**

Ask questions over messy Indian documents (electricity bills, certificates,
forms) in plain language and get answers grounded **only** in the document,
with the exact source cited — or an honest *"Not found in the document"*
instead of a hallucinated guess.

## Why this matters
Indian paperwork is scanned, stamped, mixed-language and dense. People don't
need another chatbot that guesses — they need answers they can trust, traced
back to the exact field in their own document. That honesty ("I don't know"
when a field is missing) is the core design principle, mirroring Patram 1.5's
document-reading philosophy.

## Architecture
```
page image ──► Patram 1.5 (BharatGen, 7B VLM) ──► extracted fields/text
                                                          │
question ──► chunk (overlap) ──► TF-IDF embed ──► cosine retrieve
                                                          │
                              answer + source cited, or refuse below threshold
```

- `patram_client.py` — the Patram layer: sends a page image + question to a
  self-hosted Patram 1.5 served with vLLM (OpenAI-compatible API), with a
  system prompt that forces cite-or-refuse. BharatGen lists ~24 GB GPU memory
  for Patram, so the weights are not bundled; set `PATRAM_BASE_URL` to your
  endpoint. Weights: `huggingface.co/bharatgenai/Patram1.5-7B`.
- `app.py` — the grounded Q&A layer, runnable anywhere with zero installs:
  chunking with overlap, TF-IDF embeddings (baseline; swappable for
  sentence-transformers), cosine retrieval, and a confidence threshold (0.18)
  below which it refuses instead of guessing. In production, Patram's
  extracted text feeds this same layer.
- `evaluate.py` — a small honest evaluation: grounded answers *and* refusals.

**Honest status:** the Q&A layer and evaluation below are run and verified.
The Patram client is implemented against the documented vLLM serving route
but was not run end-to-end for this submission (no 24 GB GPU available
before the deadline) — it fails loudly with setup instructions when no
endpoint is configured rather than faking a reading.

## Run it
```bash
python3 app.py        # 3 demo questions, then ask your own. No installs, no API key.
python3 evaluate.py   # 5/5 passed, including 3 refusal cases
```

Demo:
- "What is the electricity bill amount and due date?" → Rs 1,486, 28 Dec 2026, cited
- "What is the student's CGPA and college?" → 8.40, IIT (BHU) Varanasi, cited
- "What is the passport number?" → Not found. No guessing.

## Roadmap
- Patram 1.5 end-to-end on scanned/handwritten/mixed-language pages
- Neural embeddings (sentence-transformers) + vector DB (Chroma/FAISS)
- Hindi + regional-language questions
- Page/field-level citations highlighted on the original scan

Built by Nimmala Abhinav Sree Raghavendra, B.Tech '27, IIT (BHU) Varanasi.
