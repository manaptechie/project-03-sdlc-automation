# Retrieval evaluation

Run from the project root after installing requirements:

```powershell
.venv\Scripts\python.exe cli.py evaluate --k 3 --mode all --output evaluation/results.json
```

- `retrieval_labels.json`: 14 classroom relevance judgments over `sample_brd.md` and `retrieval_demo.md`.
- `results.json`: actual default-config hashing-vector, BM25 and RRF metrics, per-query rankings, dataset hash and configuration.
- Judgments refer to document names and original requirement ids, not random chunk revision ids.
- The evaluator creates an isolated temporary index and does not read/modify uploaded documents.

Recall@K counts unique relevant results over all labeled relevant chunks. Precision@K uses fixed K,
not the number returned. MRR averages the reciprocal rank of the first relevant chunk, or zero.
Unfilled/duplicate result slots do not improve the metrics. Missing labels are errors. Neighbor
expansion is disabled. A high score on two small documents is not production validation.

The README contains the observed metrics and backend limitations. Use additional independent domain
labels before choosing a semantic model, reranker or production relevance threshold.
