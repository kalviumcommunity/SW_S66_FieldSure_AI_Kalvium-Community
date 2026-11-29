# FieldSure AI — Viva Demonstration Guide

This guide is the script for a live demonstration of FieldSure AI using the five documents in [`demo-documents/`](demo-documents/). Every expected answer below was produced by the real pipeline (`src.server:app`, local MiniLM embeddings, extractive answer mode) in an end-to-end test run on 29 November 2026. Wording and scores are deterministic for the same documents and settings.

---

## 1. Before the viva (once, with internet)

```bash
cd "/Users/shebin.cee/Kalvium/sem 5/Sprint/FieldSure-RAG"
uv sync                                               # Python dependencies (incl. pytest)
uv run python -m src.knowledge_base warmup            # loads the ~80 MB embedding model into data/models/
(cd frontend && npm install)                          # frontend dependencies
```

After this, the demo works **without internet** (no API key is needed in the default answer mode).

Rehearse once, then start the viva from an empty knowledge base so you can show uploading live:

```bash
uv run python -m src.knowledge_base reset --yes       # deletes data/knowledge_base/ (documents + index)
```

---

## 2. Recommended demonstration flow (about 10 minutes)

| Step | What you do | What to point out |
| :-- | :-- | :-- |
| 1 | Open `http://localhost:3000`. The top bar shows **Connected**. The empty state says *Start by adding your guidance documents*. | The backend is running, and the knowledge base starts empty. Nothing is pre-loaded or hidden. |
| 2 | Click **Add documents** and select all five PDFs in `demo-documents/`. | The upload queue shows *Reading and indexing…* and then *Indexed · 12 chunks* and so on. The sidebar lists each document with its pages and chunk count. The footer shows **Search: Semantic + keyword** and **Index: 59 chunks**. |
| 3 | Upload `01_dengue_prevention_and_control.pdf` again. | It shows **Already indexed — skipped**. Duplicates are detected by SHA-256 content hash, so nothing is processed twice. |
| 4 | Ask Q1–Q3 (direct retrieval). | The answer is quoted verbatim, and every statement carries a **[1]** citation chip. Under **Sources** you see the document title, section, page, file name and score. The passage is open, with the quoted sentences **highlighted**. |
| 5 | Ask Q4–Q7 (paraphrased questions). | The question wording differs from the document. For example, Q4 never says "NSAIDs" and Q7 never says "sanitizer", yet the right passage is found. This is semantic search. |
| 6 | Ask Q8 (cross-document). | The citations come from two different PDFs ([1] dengue, [2] and [3] malaria). |
| 7 | Ask Q9–Q11 (procedures and statistics). | Section-level traceability. Click a citation chip to jump to its passage. |
| 8 | Ask Q12–Q14 (insufficient information). | A safe refusal in amber, with the reason shown. For example: *Closest passage scored 0.24, below the 0.42 evidence threshold*, or *Not mentioned in any document: Kerala.* |
| 9 | Ask Q15 (out of scope). | Refused, with no sources. |
| 10 | In the sidebar, remove the malaria PDF (**×** then **Remove**). Re-ask Q3. Then re-upload the PDF and ask Q3 again. | First it is refused (score 0.33). After the re-upload it is answered again. The knowledge base changes at runtime, with no restart. |
| 11 | (Optional) Stop the backend and ask a question. | The top bar shows **API unreachable · Retry**, and the turn shows a clear error with an **Ask again** button. |

---

## 3. Demo questions and verified answers

**Legend for the RAG capability column:**
- **Direct**: direct retrieval
- **Semantic**: semantic search on paraphrased wording
- **Cross-doc**: retrieval across multiple documents
- **Citation**: source-level citations
- **Refusal**: safe refusal

### Direct retrieval

**Q1. What are the warning signs of severe dengue?**
- Expected answer:
  - People who are infected with dengue for a second time are at greater risk of severe dengue [1].
  - WHO lists these symptoms of severe dengue: Severe abdominal pain; Persistent vomiting; Rapid breathing; Bleeding gums or nose; Fatigue; Restlessness; Blood in vomit or stool; Being very thirsty; Pale and cold skin; Feeling weak [1].
  - People with any of these severe symptoms should seek care immediately [1].
  - A field worker who finds these signs during a household visit should help the person reach care immediately … urgent referral to the nearest health facility [1].
- Source: *Dengue Awareness and Prevention for Field Teams* › Warning signs of severe dengue › pages 1–2 (score 0.87)
- Demonstrates: Direct, Citation. A list lead-in is quoted together with its list items.

**Q2. When do malaria symptoms usually start after a mosquito bite?**
- Expected answer: Symptoms usually start within 10 to 15 days of being bitten by an infected mosquito [1].
- Source: *Malaria Awareness and Prevention Guide* › Symptoms and when they appear › page 1 (0.83)
- Demonstrates: Direct. A precise one-sentence answer.

**Q3. What are the two core vector control interventions for malaria?**
- Expected answer: WHO describes two core vector control interventions for preventing malaria in communities: insecticide-treated nets (ITNs) and indoor residual spraying (IRS) [1].
- Source: *Malaria Awareness and Prevention Guide* › Preventing malaria in communities › page 2 (0.85)
- Demonstrates: Direct. Also used in step 10 (delete and re-add).

### Semantic search with differently worded questions

**Q4. Should I take ibuprofen if I think I have dengue?**
- Expected answer: Non-steroidal anti-inflammatory drugs such as ibuprofen and aspirin should be avoided because they can increase the risk of bleeding [1].
- Source: *Dengue …* › Treatment and pain relief › page 2 (0.61)
- Demonstrates: Semantic. A personal, conversational question is matched to formal guidance.

**Q5. How can families stop mosquitoes from breeding around their homes?**
- Expected answer:
  - Aedes mosquitoes lay eggs in or near standing water, so removing water-holding containers around homes is a key household and community measure [1].
  - WHO recommends covering, emptying and cleaning domestic water storage containers on a weekly basis [1].
  - CDC advises that once a week, households should empty and scrub, turn over, cover, or throw out items that hold water … [1].
  - Inspect the surroundings, with permission, for standing water and other mosquito breeding sites [2].
- Sources:
  - [1] *Dengue …* › Removing mosquito breeding sites › page 2 (0.56)
  - [2] *Public Health Field Worker Responsibilities* › Household visit procedure › page 1 (0.53)
- Demonstrates: Semantic, Cross-doc. The WHO and CDC sentences never use the question's words; they match through meaning.

**Q6. Is it safe to give a child several vaccines at once?**
- Expected answer:
  - Combination vaccines are as safe and effective as individual vaccines [1].
  - Receiving several vaccines at the same visit does not overwhelm the immune system [1].
- Source: *Vaccination Awareness for Community Outreach* › Vaccine safety › page 1 (0.67)
- Demonstrates: Semantic.

**Q7. What can be used to clean hands when soap and water are not available?**
- Expected answer:
  - If soap and water are not available, CDC advises using a hand sanitizer that contains at least 60% alcohol [1].
  - Wet your hands with clean, running water, turn off the tap and apply soap [2].
- Sources: *Community Sanitation and Hand Hygiene* › [1] When soap and water are not available, [2] How to wash hands correctly › page 2 (0.73)
- Demonstrates: Semantic. "Sanitizer" never appears in the question.

### Retrieval across multiple documents

**Q8. How is dengue spread compared with malaria?**
- Expected answer:
  - It spreads to people through the bites of infected mosquitoes, primarily the Aedes aegypti mosquito [1].
  - The mosquitoes that spread dengue are active during the day … [1].
  - Malaria mostly spreads to people through the bites of some infected female Anopheles mosquitoes [2].
  - The infection is caused by a parasite and does not spread from person to person [3].
- Sources:
  - [1] *Dengue …* › What dengue is › page 1 (0.55)
  - [2] *Malaria …* › How malaria spreads › page 1 (0.54)
  - [3] *Malaria …* › What malaria is › page 1 (0.48)
- Demonstrates: Cross-doc, Citation.

### Procedures and statistics (traceable citations)

**Q9. What should a field worker do if they find someone with danger signs during a home visit?**
- Expected answer: If any household member shows a danger sign, the field worker must refer the person to the nearest health facility immediately and must not wait for the next scheduled visit [1].
- Source: *Public Health Field Worker Responsibilities* › Referral of danger signs › pages 1–2 (0.62)
- Demonstrates: Semantic, Citation. This comes from the synthetic procedures document.

**Q10. What information must a referral slip contain?**
- Expected answer: Every referral needs a completed referral slip that records the person's name, age, symptoms and the time of referral [1].
- Source: *Public Health Field Worker Responsibilities* › Referral of danger signs › pages 1–2 (0.60)
- Demonstrates: Direct. A precise detail retrieved from a longer section.

**Q11. How many children missed out on vaccination in 2025?**
- Expected answer:
  - The proportion of children receiving a first dose of measles vaccine was 84% in 2025 [1].
  - In 2025, 13.5 million children missed out on any vaccination. These are called zero-dose children [1].
  - A further 6 million children were only partially vaccinated [1].
- Source: *Vaccination …* › Global immunization coverage in 2025 › pages 1–2 (0.73)
- Demonstrates: Direct, Citation. Numbers are quoted exactly, never paraphrased.

### Insufficient information (in-domain, but not in the documents)

**Q12. What is the dose of artemether-lumefantrine for a 15 kg child?**
- Expected answer: **Refused.** *Closest passage scored 0.24, below the 0.42 evidence threshold.*
- Source: none
- Demonstrates: Refusal. No invented dosing; the malaria guide intentionally contains no doses.

**Q13. What temperature should vaccines be stored at?**
- Expected answer: **Refused** (best match 0.34, below 0.42).
- Source: none
- Demonstrates: Refusal. The topic is plausible, but no document states it.

**Q14. How many dengue cases were reported in Kerala last month?**
- Expected answer: **Refused.** *The indexed documents don't mention "Kerala", so I can't answer this reliably.*
- Source: none
- Demonstrates: Refusal through the unknown-term guardrail. Retrieval alone found the global dengue statistics (0.58), but they don't answer a question about Kerala.

### Out of scope

**Q15. Who won the 2022 FIFA World Cup?**
- Expected answer: **Refused** (best match 0.17).
- Source: none
- Demonstrates: Refusal. Also try *"Write a Python function to reverse a string"* (0.07).

> **Tip:** the six suggested questions on the start screen are Q1, Q4-style ("Which painkillers should be avoided in dengue?"), Q2, Q7, Q6 and Q9. Clicking one asks it immediately.

---

## 4. How to explain the pipeline (talking points)

1. **Ingestion** (`src/knowledge_base.py`):
   - **Extraction:** PDFs are read page by page with `pypdf`. Running headers and page numbers are removed, wrapped lines are re-joined, and headings and bullets are restored (`src/text_structure.py`).
   - **Cleaning:** `src/ingestion/cleaner.py` normalises the text.
   - **Chunking:** text is split into chunks of about 300 tokens with a 40-token overlap that never cross a section heading (`split_token_structural`).
   - **Tagging:** each chunk records its document, section, page range and a stable chunk ID (for example `bccd5918ec21f800-0004`).
2. **Embeddings:**
   - **Model:** `all-MiniLM-L6-v2`, run locally through ONNX Runtime, which already ships with ChromaDB. It produces 384-dimensional vectors.
   - **Fallback:** if the model can't load, the system falls back to the project's hashed bag-of-words vectors (`EMBEDDING_BACKEND=hash`).
3. **Vector store:** ChromaDB uses a persistent cosine collection under `data/knowledge_base/chroma/`. The original files are kept, so the index can always be rebuilt.
4. **Hybrid retrieval:**
   - **Score formula:** score = 0.65 × semantic cosine similarity + 0.35 × IDF-weighted keyword coverage.
   - **Why hybrid:** semantic similarity catches paraphrases, and keyword coverage keeps exact terms such as drug names, places and acronyms important.
5. **Guardrails:**
   - **Evidence threshold:** if the best chunk scores below **0.42**, the system refuses. Only chunks scoring at least 80% of the best one are cited.
   - **Unknown terms:** if a question names something (a place, drug or organisation) that appears in no document, it is refused.
   - **Empty knowledge base:** the system asks you to upload documents first.
6. **Answer generation:**
   - **Extractive (default):** the answer selects the best sentences and list items from the evidence and quotes them verbatim with `[n]` citations. Hallucination is impossible by construction, every quoted span is highlighted in its passage, and it works offline.
   - **LLM mode (`ANSWER_MODE=llm`):** the numbered evidence goes to your OpenAI-compatible model with strict grounding rules (`prompts/system_prompt_grounded_rag.txt`). Citation numbers that don't exist are removed. If the model call fails, the system falls back to extractive mode and shows a note.
7. **Streaming:** `POST /query/stream` sends a `citations` event first, then the answer word by word, then `done`.

**Likely viva questions:**
- *Why not always use an LLM?*
  - Extractive answers cannot hallucinate and need no paid API or network, which matters for field use and for a reliable demo.
  - LLM mode is available when fluent synthesis is wanted.
- *How were the thresholds chosen?*
  - Calibrated on about 40 test questions against these documents.
  - Answerable questions scored 0.53–0.88, and out-of-scope ones 0.06–0.17.
  - Questions with missing details scored 0.24–0.34, unless they named a missing entity; those are caught by the unknown-term check.
- *What if the same file is uploaded twice?*
  - Identical bytes give the same SHA-256, so the upload is skipped.
  - The same filename with new content replaces the old version and its chunks.

---

## 5. Honest limitations (say these before an examiner finds them)

- **Partly covered questions:**
  - Extractive mode can't fully judge whether a related sentence actually answers the question.
  - *"What is the treatment for cholera?"* returns the sentence that links poor sanitation to cholera rather than refusing. The sanitation guide doesn't cover cholera treatment.
  - LLM mode handles this better.
- **Narrative questions:**
  - *"My neighbour's child has a fever and is bleeding from the gums — what should I do?"* scores 0.37 and is refused, a conservative false refusal.
  - Shorter, direct phrasing works better.
- **Negation:** embeddings don't model negation well. *"…if I don't have soap"* retrieves the handwashing steps first; the phrasing in Q7 avoids this.
- **Fallback mode:** with `EMBEDDING_BACKEND=hash`, retrieval is lexical only. It stays safe (it never answered an out-of-scope question in testing) but refuses more paraphrases.
- **Scope of calibration:** the thresholds were calibrated on this demo corpus. A different corpus may need re-tuning (`RETRIEVAL_MIN_SCORE`).
- **Document provenance:**
  - The demo documents are summaries of public WHO and CDC pages, prepared for testing.
  - The field-worker procedures document is **synthetic**, and is labelled as such inside the document.

---

## 6. Troubleshooting during the demo

| Symptom | Fix |
| :-- | :-- |
| Top bar says **API unreachable** | Start the backend (terminal 1). Check that the port matches `NEXT_PUBLIC_RAG_API_URL` in `frontend/.env.local` (default `http://localhost:8001`). |
| Top bar says **Loading search model…** for a long time | This is the first run without the cached model, and it needs internet once. Run `uv run python -m src.knowledge_base warmup`. |
| Sidebar footer says **Keyword only (offline fallback)** | The MiniLM model could not be loaded, so answers use lexical search. Run `warmup` with internet, then restart the backend. |
| An answer differs from this guide | Check that only the five demo PDFs are indexed (`uv run python -m src.knowledge_base list`). |
| You want a clean start | Run `uv run python -m src.knowledge_base reset --yes`, then restart the backend. |
| You want to prove retrieval in a terminal | Run `uv run python -m src.knowledge_base search "warning signs of severe dengue"`. It prints the semantic, keyword and hybrid scores. |
