# MS MARCO Retrieval — BM25, Dense Retrieval & RRF

Notebooks and starter-kit code from an Information Retrieval course, covering classical lexical search (BM25), dense retrieval with sentence embeddings, rank fusion (RRF), and a final retrieval challenge on MS MARCO.

## Highlights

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
├── notebooks/                     # weekly course notebooks (prep + in-class)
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

- These are **coursework / lab exercises** and a **class challenge** completed during the Information Retrieval course.
- Notebooks were renamed from `2026-IR-notebook-N-...-todo.ipynb` to `notebookN_topic.ipynb`; content is unchanged.
- No hard-coded API keys or secrets were found during cleanup.
- Excluded from the repo:
  - MS MARCO data dumps (`our.msmarco.docs.tsv`, `our.msmarco.queries.tsv`, `our.msmarco.gold.tsv`);
  - `data/` subdirectories inside the challenge kits (corpus/query parquet, cached embeddings, qrels);
  - bulk ranking dumps over ~10 MB (`submission_data.json`, `submission_data.json.zip`, `tfidf_baseline.json`) — only the two small sample submissions are kept;
  - `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.DS_Store`.
- The reference solution notebook had its bulky printed-corpus outputs cleared; code cells are preserved.
