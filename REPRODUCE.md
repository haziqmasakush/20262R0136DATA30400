# Reproduce the best hybrid submission

The best observed Kaggle score was 0.42894. The method uses the original
`intfloat/e5-small-unsupervised` model, not the fine-tuned checkpoint.
Its immutable model revision is `b1dcdb2d95955c553aa81e4fd759c2cd77d5c0d4`.

## Environment and data

Use the same Python version recorded in `results/environment.json` and an
NVIDIA GPU compatible with the pinned PyTorch CUDA 12.8 build. The original
experiments used an L4 GPU. CPU execution is available with `--device cpu`,
but exact rankings can vary across hardware or package versions.

In your active Python environment, install:

```bash
python -m pip install -r requirements.txt
```

Download the course-provided dataset yourself and extract it to `data/`.
Prediction needs `catalog.json` and `test_queries.json`. The other supplied
files are used by the experiment notebook. Do not commit the course data.

## Run from the repository root

```bash
bash run.sh --data-dir data --output outputs/reproduced/2024320329_final.csv
```

Set `PYTHON_BIN` if your shell's default Python is not your intended environment.
Paths are configurable; the program contains no SageMaker-specific paths.
The public model is downloaded on first use. Subsequent runs reuse `hf/`.
All review processing runs on the executing machine, without an external
LLM or embedding inference API.

## Compare with the saved best submission

```bash
bash run.sh --data-dir data \
  --output outputs/reproduced/2024320329_final.csv \
  --reference-csv /path/to/saved/best/2024320329_final.csv
```

The script validates every output row and reports the number of rows that
differ from the reference. Zero differing rows confirms identical prediction
contents. A JSON manifest records package versions, input and output hashes,
and any reference comparison. Verified on the student's AWS L4 instance: all 19,858 prediction rows matched the saved best submission, with zero differing rows. Runtime was approximately 5.8 minutes.

## Method

1. Join title, store, features, and description, recursively flattening lists
   and dictionaries and treating missing fields as empty text.
2. Build Lucene-style BM25 with k1=1.5, b=0.75, English stopword removal,
   and the default BM25S tokenizer. Concatenate the five reviews for BM25.
3. Encode product text with the `passage: ` prefix and each review with
   `query: `. Use 512-token truncation and batches of 64. Normalize each
   embedding, average the five review embeddings, then normalize again.
4. Retrieve the top 100 products from each method. Fuse using
   `0.5 / (20 + BM25 rank) + 0.5 / (20 + dense rank)`, omitting a term if
   the product is absent from that method's top 100. Ranks start at one;
   ties are resolved by catalog row index.
5. Return the ten highest-scoring distinct product IDs per query.

The final method requires no task-specific training or trained model files.
Ranking fine-tuning and its weaker results are documented separately in
`notebooks/experiments.ipynb` and `results/`.
