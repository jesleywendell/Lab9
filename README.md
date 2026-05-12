# Lab 9 — Advanced RAG Pipeline (HNSW + HyDE + Cross-Encoders)

A production-grade Retrieval-Augmented Generation pipeline for searching private medical manuals, built entirely with local, open-source models — no API keys required.

> Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por José Veloso Soares.

---

## Architecture Overview

```
User query (colloquial)
        │
        ▼
  [HyDE] flan-t5-base generates a hypothetical technical document
        │
        ▼
  Bi-Encoder embeds the hypothetical doc → dense vector
        │
        ▼
  HNSW index (FAISS) → Top-10 candidates  (wide funnel)
        │
        ▼
  Cross-Encoder scores each (query, doc) pair
        │
        ▼
  Top-3 documents injected into LLM context
```

---

## Project Structure

```
lab9/
├── data/
│   └── documents.py       # 22 medical manual fragments
├── indexer.py             # Builds and persists the HNSW index
├── hyde.py                # HyDE: hypothetical document + embedding
├── retriever.py           # Bi-encoder top-10 search
├── reranker.py            # Cross-encoder re-ranking
├── main.py                # End-to-end pipeline entry point
└── requirements.txt
```

---

## Models Used (all local, no API key)

| Role | Model | Size |
|------|-------|------|
| Embeddings (bi-encoder) | `sentence-transformers/all-MiniLM-L6-v2` | ~90 MB |
| Hypothetical doc generation (HyDE) | `google/flan-t5-base` | ~250 MB |
| Re-ranking (cross-encoder) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~90 MB |

---

## Setup & Run

```bash
pip install -r requirements.txt
python main.py
```

The first run downloads the models (~430 MB total) and builds the HNSW index. Subsequent runs reuse the saved index file.

---

## Analytical Note: HNSW Hyperparameters vs. KNN RAM Usage

### Exact KNN
Brute-force KNN stores only the raw embedding matrix. For `N` vectors of dimension `d` in float32:

```
RAM = N × d × 4 bytes
```

For 1 million 384-dimensional vectors: **~1.5 GB**. No overhead, but query time is O(N·d) — linear scan over every vector.

### HNSW
HNSW builds a multi-layer navigable graph. Each vector stores `M` bidirectional edges per layer on average. The extra RAM for the graph structure is:

```
graph overhead ≈ N × M × layers × 8 bytes  (pointer size)
```

Two key hyperparameters control this trade-off:

| Parameter | What it does | RAM impact |
|-----------|-------------|------------|
| **M** | Number of edges each node keeps per layer | Linear — doubling M roughly doubles graph RAM |
| **ef_construction** | Beam width during index build | **Build-time only** — does NOT affect query-time RAM, only build speed and recall quality |

**Practical comparison** for 1M vectors, d=384, M=32:

| Method | Index RAM | Query time complexity |
|--------|-----------|----------------------|
| Exact KNN | ~1.5 GB | O(N) |
| HNSW (M=16) | ~1.7 GB | O(log N) |
| HNSW (M=32) | ~1.9 GB | O(log N) |
| HNSW (M=64) | ~2.3 GB | O(log N) |

**Key insight:** HNSW pays a moderate RAM premium (10–60% over raw KNN storage) in exchange for sub-linear query time. Increasing `M` improves recall and slightly reduces query latency at the cost of higher RAM. `ef_construction` only matters at index-build time — a higher value yields better graph quality without any runtime memory penalty.

In a production server handling millions of vectors, HNSW makes semantic search feasible where exact KNN would be prohibitively slow, and the RAM overhead is manageable and predictable.
