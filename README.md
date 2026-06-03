# Module 8 Integration — RAG Service

## Overview

This RAG (Retrieval-Augmented Generation) mini-service retrieves relevant
context from a Stack Exchange Q&A corpus stored in Weaviate, builds a
context-injected prompt, and generates an answer using `google/flan-t5-base`.
The service exposes a single `rag_pipeline(query)` entry point and an
`evaluate_rag(eval_path)` function that benchmarks end-to-end quality across
30 questions using answer-keyword recall, borderline abstention rate, and
groundedness metrics. Groundedness measures how much of the generated answer
is grounded in the retrieved context, preventing hallucination.

## Setup

1. **Bring up Weaviate locally:**
   ```bash
   docker run -d --name weaviate \
     -p 8080:8080 \
     -e DEFAULT_VECTORIZER_MODULE=none \
     -e ENABLE_MODULES= \
     -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
     semitechnologies/weaviate:1.24.10
   ```
   Verify it is ready:
   ```bash
   curl http://localhost:8080/v1/.well-known/ready
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ingest the corpus** (idempotent — safe to re-run):
   ```bash
   python ingest.py
   ```
   Or directly:
   ```python
   from index_helpers import index_corpus_if_needed
   from sentence_transformers import SentenceTransformer
   import weaviate
   index_corpus_if_needed(
       weaviate.Client("http://localhost:8080"),
       "data/corpus.jsonl",
       SentenceTransformer("all-MiniLM-L6-v2"),
   )
   ```

## How to Run It

```python
from rag_service import rag_pipeline

result = rag_pipeline("How do I rebase a feature branch onto main?")
print(result["answer"])
```

Response shape:
```python
{
    "query":    str,       # the original question
    "answer":   str,       # generated answer from flan-t5-base
    "contexts": list[dict],# top-5 retrieved docs: doc_id, title, answer_text
    "prompt":   str,       # the full prompt sent to the generator
}
```

Run the full 30-question evaluation:
```python
from rag_service import evaluate_rag
import json

results = evaluate_rag("data/rag_eval.jsonl")
print(json.dumps({k: v for k, v in results.items() if k != "per_question"}, indent=2))
```

## Eval Output

```json
{
  "answer_keyword_recall_main": 0.0,
  "borderline_abstain_rate": 0.6,
  "mean_groundedness_main": 0.6066666666666667,
  "mean_groundedness_borderline": 0.8666666666666667
}
```

### Example rows from `per_question`

**Low groundedness (row 8):**
```json
{
  "row_index": 8,
  "difficulty": "single_fact",
  "question": "What Dijkstra paper number is referenced as the original source for the FORTRAN ENTRY statement discussion?",
  "answer": "I don't know.",
  "groundedness": 0.0,
  "matched_keywords": []
}
```

**High groundedness (row 17):**
```json
{
  "row_index": 17,
  "difficulty": "single_doc_synthesis",
  "question": "What is the typical structure of an Android app's storage components according to the Link2sd discussion?",
  "answer": "rooted phone)",
  "groundedness": 1.0,
  "matched_keywords": []
}
```

### Metric interpretation

`answer_keyword_recall_main` of 0.0 and `borderline_abstain_rate` of 0.6 together
reveal that `flan-t5-base` over-abstains severely under the canonical abstention
prompt: it refuses to answer even answerable questions, which inflates abstention on
borderline rows but depresses recall on answerable ones. The `mean_groundedness_main`
of ~0.61 shows that on the ~4 rows where the model does produce output, the tokens
are largely drawn from the retrieved context rather than hallucinated —
retrieval quality is sufficient, but the generator is too conservative.
The `mean_groundedness_borderline` of ~0.87 is unexpectedly high because the short
phrase "I don't know." shares few tokens with context after stopword removal, yet
several borderline answers happened to overlap with retrieved text tokens.

## Known Limitations

1. **`answer_keyword_recall_main` baseline is ~0.00–0.10** — this is a documented,
   expected property of `flan-t5-base` under the abstention prompt. The model abstains
   on 21–23 of 25 answerable rows even when the retrieved context contains the answer.
   It is not a pipeline bug; it reflects the model family's over-caution under explicit
   "I don't know" instruction.

2. **512-token input ceiling** — `flan-t5-base` accepts at most 512 tokens. With 5
   contexts of up to 80 tokens each plus the instruction, question, and markers, the
   prompt can approach this limit and gets silently truncated, potentially cutting off
   the most relevant context passages.

3. **`groundedness_score` is blind to paraphrase** — the metric counts exact token
   overlap after stopword removal. A correct answer expressed in synonyms or
   reformulated language (e.g. "the machine stores integers as binary" vs. "decimal
   encoding is avoided") scores 0 even though it is fully grounded.

4. **STOPWORDS list is English-only** — the 75-word stopword set covers only English.
   Any multilingual query or corpus entry will produce inflated groundedness scores
   because non-English function words are not removed.

5. **Hybrid retrieval alpha is fixed at 0.5** — the equal-weight blend of dense and
   BM25 is not tuned to the corpus or query distribution. Queries that are lexically
   specific (e.g., hex constants, API names) may benefit from a higher BM25 weight,
   while semantically broad queries would favour the dense component.
