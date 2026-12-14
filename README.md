# NovaPay HR, Compensation & Benefits Policy Assistant (Project 4)

A retrieval-augmented (RAG) assistant that answers employee questions using only
`novapay_global_hr_manual_50p.pdf`. Every answer carries its source page. Questions the manual
does not answer return exactly `[not found]`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# place novapay_global_hr_manual_50p.pdf in data/
python main.py                      # runs Q1-Q5
python main.py "your question"      # ask anything
python -m unittest discover -s tests -v
python probe.py                     # extra limitation checks
```

```python
from rag import answer
answer("How much paternity leave do I get?")   # {"answer": "...", "sources": [39]}
```

## Architecture and workflow
```
PDF -> pypdf extraction -> header/footer removal -> sentence-aware chunking (with overlap)
    -> all-MiniLM-L6-v2 embeddings -> ChromaDB (persisted in chroma_db/)

question -> embed -> top-4 cosine search -> grounding -> {"answer", "sources"}
                                              |- LLM mode (if LLM_API_KEY is set)
                                              |- extractive mode (no key)
```

| Stage | Implementation (`rag.py`) |
|---|---|
| PDF ingestion | `load_pages`: pypdf, page by page; strips the running header and footer |
| Chunking | `chunk_page`: whole sentences, about 800 characters, up to 150 characters of overlap. Chunks never cross pages, so each has one exact page number. 98 chunks |
| Embeddings | all-MiniLM-L6-v2 (384 dimensions), run locally with ONNX Runtime |
| Vector database | ChromaDB `PersistentClient`, cosine space, chunk IDs like `p11-c1` |
| Persistence | A SHA-256 fingerprint of the PDF and chunk settings is stored with each chunk. If unchanged, the database is loaded without re-embedding |
| Sources | Page numbers of the passage used |
| Secrets | Read from `.env` or environment variables; `.env` is git-ignored |

### Grounding and not-found handling
**Extractive mode** (used when `LLM_API_KEY` is unset, and by `tests/test_rag.py`) quotes sentences from the best retrieved chunk, so it cannot invent text. A chunk is accepted only if cosine similarity is at least 0.30, it contains at least 70% of the question's terms (weighted so rare words count more), and identifiers such as `Band-3` or `Tier-1` match exactly. Otherwise the answer is `[not found]`.

**LLM mode** (used for the outputs below, with `gemini-3.5-flash-lite` via Gemini's OpenAI-compatible endpoint) sends the retrieved chunks to any OpenAI-compatible API with a context-only prompt at temperature 0. An answer that cites none of the retrieved pages is replaced by `[not found]`.

## Assessment questions and results

| # | Question | Expected (from the PDF) | Actual answer | Source | Match |
|---|---|---|---|---|---|
| Q1 | What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers? | 12-month cliff (25% vests); 4 years / 48 months total, remaining 75% in 12 equal quarterly installments (p. 11) | The mandatory cliff period for Band-3 ESOP grants is 1 year (12 months), at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | [11] | Yes |
| Q2 | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | [not found]: the manual has no cafeteria menu | [not found] | [] | Yes |
| Q3 | What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities? | $350 USD per night, excluding local occupancy taxes (p. 27) | The maximum daily hotel lodging reimbursement cap for Tier-1 international cities is $350 USD per night (excluding local occupancy taxes). | [27] | Yes |
| Q4 | How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken? | 6 weeks (30 working days), within 6 months (26 weeks) of birth or adoption placement (p. 39) | Full-time NovaPay employees are entitled to 6 weeks of 100% paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | [39] | Yes |
| Q5 | What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card? | [not found]: the manual has no credit card APR | [not found] | [] | Yes |

The raw output is in `outputs/results.json`.

## Execution output
Image rendered from the captured terminal log (`outputs/run_log.txt`).

![Execution output](outputs/execution_output.png)

## Known limitations
`probe.py` passes **7 of 9** extra questions in offline extractive mode, and **9 of 9** in Gemini LLM mode (`gemini-3.5-flash-lite`). The two extractive-mode failures:
- **Maternity leave returns the paternity policy (p. 39).** The wording overlaps heavily, and the manual
  text does not state a maternity entitlement. The correct result is `[not found]`.
- **"Can dads take time off when a baby is born?" returns `[not found]`.** The term check does not
  understand synonyms.

The extractive thresholds were set by hand on a small set of questions, so treat them as tuned to this manual.

## About the corpus
47 of the 50 pages repeat generic procedural text. The specific figures used by these questions are on
pages 11, 27 and 39. The manual is marked "Confidential - Do Not Distribute", so the PDF is git-ignored.

## Note on the embedding model
By default ChromaDB downloads `all-MiniLM-L6-v2` on first run (verified on macOS with Python 3.13). If your environment cannot reach the model hosts, set `EMBEDDING_MODEL_DIR` to a local folder containing `model.onnx` and `tokenizer.json`.
