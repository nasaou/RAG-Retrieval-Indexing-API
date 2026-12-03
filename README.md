<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/hero-dark.svg"><img alt="RAG Retrieval and Indexing API: recall at 10 of 0.84 on SciFact, 0.04 seconds per query without rerank (was 0.6), 135 labelled queries." src="docs/images/readme/hero.svg" width="100%"></picture>

<br>

## What it does

A small service that only does retrieval. You send it documents once. Later you send a question and it returns the most relevant passages. It does not call a language model.

Each query runs two searches: meaning (FAISS with MiniLM embeddings) and keywords (BM25). The two scores are merged, 70% meaning and 30% keywords. An optional cross-encoder can then re-order the best candidates.

## Numbers

Measured with the service's own retrieval code on SciFact, a public benchmark of 5,183 science abstracts. I used 135 of its 300 labelled test queries, taken in query-ID order. Recall is the share of the labelled relevant documents found in the top results.

| Top results | Recall, no rerank | Recall, with rerank |
|---|---|---|
| 3 | 0.713 | 0.734 |
| 10 | 0.841 | 0.835 |

The reranker puts the right document slightly higher (mean reciprocal rank at 3: 0.652 to 0.680). That gain is small for 135 queries and I would not call it proven. It also costs time: about 1.4 s per query with it, 0.04 s without, on a 2-CPU laptop.

The fix: the service used to reload the embedding model and the index from disk on every request. It now loads them once. Query time without rerank went from 0.6 s to 0.04 s, and the results are identical (checked on 15 queries).

Limits: SciFact is public science text, not your own documents. Only 135 of 300 queries were run. One machine, CPU only.

## Run it

```bash
uv sync
echo "HF_TOKEN=your_token" > .env
uv run uvicorn main:app --port 8000
```

Then `POST /index` with your documents and `POST /retrieve` with a query. Set `"enable_rerank": false` to skip the reranker.

## Where things are

| File | What it does |
|---|---|
| `service.py` | Hybrid search, score merge, reranker, shared retriever |
| `main.py` | The API: `/index`, `/retrieve`, `/health` |
| `schemas.py` | Request and response models |
| `test_api.py` | Indexes a few sample documents and runs one query |

## Not done yet

No evaluation on your own documents, no automatic test suite, and the cache is a local folder, so it suits one instance.
