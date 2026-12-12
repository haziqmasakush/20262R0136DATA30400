# Experiment results

Validation uses 4,000 instances held out by product ID, with seed 42.
All methods retrieve from the full 50,000-product catalog.

| Method | Validation Recall@10 | Kaggle Recall@10 |
|---|---:|---:|
| BM25 | 0.3440 | 0.36267 |
| Original E5 dense retrieval | 0.3240 | 0.34615 |
| Fine-tuned E5, full-catalog retrieval | 0.1757 | Not submitted |
| Fine-tuned E5 candidate reranker | 0.3310 | 0.35381 |
| BM25 + original E5, RRF k=60 | 0.3975 | 0.42108 |
| BM25 + original E5, RRF k=20 | 0.4080 | 0.42894 |

The best submitted method combines BM25 and the original
intfloat/e5-small-unsupervised model using equal-weight reciprocal
rank fusion, k=20, and 100 candidates from each method.

Hyperparameters were selected using local validation.
Kaggle scores are the displayed leaderboard scores, not private grading scores.
