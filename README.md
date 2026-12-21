# Lexical and Dense Passage Retrieval

BM25 ranks documents by lexical evidence. Sentence embeddings provide a second ranking based on semantic similarity. Reciprocal rank fusion combines their positions without requiring the two scoring scales to agree. The notebooks let you inspect each step against relevance judgments.

[Check the ranking tests](test_ranking.py) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Mar – Apr 2026 source files · GitHub, Oct 2026

![The BM25 parameters control term frequency saturation and document length normalization.](docs/figures/bm25.png)

_The BM25 parameters control term frequency saturation and document length normalization._ [Notebook · cell 18](notebooks/notebook2_bm25_prep.ipynb)

## What to check

An ideal ranking built only from retrieved positives inflates nDCG. With two relevant documents and just one hit at rank one, the correct binary nDCG@2 is about 0.613.

Run `python -m unittest test_pipeline test_ranking` for offline checks. The encoder and generator use test doubles in these tests.

## Test retrieval without downloading models

Run `python -m unittest test_pipeline test_ranking` with NumPy, pandas and rank_bm25. The tests exercise binary relevance, short collections, overlap boundaries, semantic splits and passage selection. A deterministic encoder and a stub generator isolate the ranking and prompt logic.

[Notebook 5](notebooks/notebook5_eval_prep.ipynb) also supports external experiments. Set `BEIR_ROOT` to a directory containing extracted scifact, nfcorpus and arguana folders. Relevance above zero counts as positive. MRR and MAP use the retrieved top ten. The optional switches `RUN_MTEB=1`, `RUN_RAG=1` and `RUN_PREFIX=1` enable separate experiments. The earlier MS MARCO baseline cells require their own datasets and models.

## Data locations and memory

Launch notebooks 3–5 in `notebooks/`. Set `MSMARCO_DIR` to the directory containing the three authorized TSV files. Use `IR_BATCH_SIZE=16` to reduce encoder working memory. The helper allocates one normalized float32 matrix per collection. A full embedding matrix and the search index still need RAM. Interrupted encoding restarts from the beginning.

The separate article challenge uses `IR_CHALLENGE_DIR` for two Parquet files and qrels. Use PyArrow 18.1.0 in a clean kernel. The loader was checked on 100 queries and 20,000 documents. No corpus is redistributed. A synthetic ranking check exercises the plots and win counts independently of model downloads.

## Validate ranking metrics without the corpus

Run `python -m unittest -v test_ranking` with NumPy installed. The test extracts the metric functions from five notebooks and applies the same five [synthetic cases](ranking_cases.json) to each. No model or private collection is needed.

For a query with two relevant documents, finding just one at rank one earns **0.6131 nDCG@2**. The ideal ranking includes both positives. An earlier implementation normalized against retrieved hits alone and awarded 1.0 in this case. Repeated document IDs now consume a rank but earn credit only once.

**Reproduction boundary** · Historical notebook outputs predate this change. Rerun the evaluation before citing scores. Full runs need the matching MS MARCO subset and relevance judgments. Never substitute the synthetic cases for benchmark data.

## What’s inside

- **Lexical search from scratch**: tokenisation, inverted index, BM25 / BM25+ / BM25L variants (notebook 2).
- **Dense retrieval**: sentence-transformers embeddings, FAISS / brute-force nearest-neighbour search, and comparison against TF-IDF baselines (notebooks 3–4).
- **Rank fusion**: Reciprocal Rank Fusion (RRF) to combine lexical and dense rankings (notebook 4).
- **Evaluation**: nDCG / MRR on MS MARCO-style qrels, MTEB-style embedding benchmarking (notebook 5).
- **Final challenge**: end-to-end retrieval pipeline with a submission script (`scripts/embed.py`) and sample submission files.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## Layout

```
information-retrieval/
├── notebooks/                     # retrieval notebooks (prep + in-class)
│   ├── notebook2_bm25_prep.ipynb        # tokenisation, inverted index, BM25
│   ├── notebook3_prep.ipynb             # embeddings & nearest-neighbour prep
│   ├── notebook3_inclass.ipynb          # in-class dense retrieval exercise
│   ├── notebook4_dense_rrf_prep.ipynb  # dense retrieval + RRF fusion
│   └── notebook5_eval_prep.ipynb       # nDCG/MRR evaluation, MTEB
└── challenge/                    # final retrieval challenge
    ├── notebooks/
    │   ├── challenge.ipynb             # student's own challenge notebook
    │   └── reference_sentence.ipynb    # reference solution from the starter kit
    ├── scripts/embed.py                # encode queries/corpus with a bi-encoder
    ├── submissions/                    # sample ranking JSON results
    │   ├── dense_minilm.json
    │   └── submissiom_data.json
    └── requirements.txt
```

### About `ir_challenge/` vs `starter_kit/`

The source material contained two near-identical trees: `ir_challenge/` (the student's working copy) and `starter_kit/` (the reference distribution). They share the same `notebooks/`, `scripts/`, `submissions/` and `requirements.txt` structure. This repo merges them: the student's own `challenge.ipynb` and the starter kit's `reference_sentence.ipynb` sit side by side under `challenge/notebooks/`, and `scripts/embed.py` is the held-out-query encoder from the starter kit.

## Notes

- Notebooks were renamed from `2026-IR-notebook-N-...-todo.ipynb` to `notebookN_topic.ipynb`; content is unchanged.
- No hard-coded API keys or secrets were found during cleanup.
- Excluded from the repo:
  - MS MARCO data dumps (`our.msmarco.docs.tsv`, `our.msmarco.queries.tsv`, `our.msmarco.gold.tsv`);
  - `data/` subdirectories inside the challenge kits (corpus/query parquet, cached embeddings, qrels);
  - bulk ranking dumps over ~10 MB (`submission_data.json`, `submission_data.json.zip`, `tfidf_baseline.json`) — only the two small sample submissions are kept;
  - `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.DS_Store`.
- The reference solution notebook had its bulky printed-corpus outputs cleared; code cells are preserved.
