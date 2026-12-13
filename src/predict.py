"""Reproduce the BM25 + original E5 hybrid submission."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

MODEL = "intfloat/e5-small-unsupervised"
REVISION = "b1dcdb2d95955c553aa81e4fd759c2cd77d5c0d4"


def field_to_text(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(field_to_text(part) for part in value)
    if isinstance(value, dict):
        return " ".join(field_to_text(part) for part in value.values())
    return str(value)


def fuse(lexical, semantic, k=20):
    scores = {}
    for ranking in (lexical, semantic):
        for rank, index in enumerate(ranking, start=1):
            index = int(index)
            scores[index] = scores.get(index, 0.0) + 0.5 / (k + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))[:10]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/reproduced/2024320329_final.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("hf"))
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(args.cache_dir.resolve())

    import numpy as np
    import torch
    import torch.nn.functional as F
    import bm25s
    from sentence_transformers import SentenceTransformer
    from importlib.metadata import version

    start = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select the PyTorch GPU environment.")

    print("1/4 Loading data and building BM25...", flush=True)
    with (args.data_dir / "catalog.json").open(encoding="utf-8") as stream:
        catalog = json.load(stream)
    with (args.data_dir / "test_queries.json").open(encoding="utf-8") as stream:
        queries = json.load(stream)
    product_ids = [row["item_id"] for row in catalog]
    if len(product_ids) != 50000 or len(set(product_ids)) != 50000:
        raise ValueError("Expected 50,000 distinct catalog product IDs.")
    if len(queries) != 19858:
        raise ValueError("Expected 19,858 test queries.")
    query_ids = [str(row["query_id"]) for row in queries]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs.")
    if any(len(row["reviews"]) != 5 for row in queries):
        raise ValueError("Each query must contain five reviews.")

    product_texts = [
        " ".join(field_to_text(row.get(field)) for field in
                 ["title", "store", "features", "description"]).strip()
        for row in catalog
    ]
    lexical = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
    tokens = bm25s.tokenize(product_texts, stopwords="en", show_progress=False)
    lexical.index(tokens, show_progress=False)
    del tokens

    print("2/4 Loading pinned E5 model and encoding 50,000 products...", flush=True)
    model = SentenceTransformer(
        MODEL, revision=REVISION, device=args.device,
        cache_folder=str(args.cache_dir.resolve()),
    )
    model.max_seq_length = 512
    model.eval()
    products = model.encode(
        ["passage: " + text for text in product_texts],
        batch_size=64, show_progress_bar=False,
        normalize_embeddings=True, convert_to_numpy=True,
    )

    print("3/4 Encoding all five reviews per test query...", flush=True)
    # Encode the entire ordered review list in one call, as in the experiment.
    reviews = model.encode(
        ["query: " + review["text"]
         for row in queries for review in row["reviews"]],
        batch_size=64, show_progress_bar=False,
        normalize_embeddings=True, convert_to_numpy=True,
    )
    query_vectors = reviews.reshape(len(queries), 5, -1).mean(axis=1)
    query_vectors /= np.maximum(
        np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12
    )
    if not np.isfinite(products).all() or not np.isfinite(query_vectors).all():
        raise ValueError("Non-finite embeddings.")
    del reviews
    catalog_tensor = F.normalize(torch.as_tensor(
        products, dtype=torch.float32, device=args.device
    ), dim=1)

    print("4/4 Retrieving and fusing top-100 candidates...", flush=True)
    fields = ["query_id"] + [f"item_id_{rank}" for rank in range(1, 11)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        with torch.inference_mode():
            for offset in range(0, len(queries), 64):
                batch = queries[offset:offset + 64]
                query_tokens = bm25s.tokenize(
                    [" ".join(review["text"] for review in row["reviews"])
                     for row in batch],
                    stopwords="en", show_progress=False,
                )
                lex_indices, _ = lexical.retrieve(
                    query_tokens, k=100, show_progress=False
                )
                batch_tensor = torch.as_tensor(
                    query_vectors[offset:offset + 64],
                    dtype=torch.float32, device=args.device,
                )
                dense_indices = (batch_tensor @ catalog_tensor.T).topk(
                    k=100, dim=1
                ).indices.cpu().tolist()
                for query, lex, dense in zip(batch, lex_indices, dense_indices):
                    indices = fuse(lex, dense)
                    row = {"query_id": query["query_id"]}
                    row.update({f"item_id_{rank}": product_ids[index]
                                for rank, index in enumerate(indices, start=1)})
                    writer.writerow(row)
                completed = offset + len(batch)
                if completed % 4096 == 0 or completed == len(queries):
                    print(f"  {completed:,}/{len(queries):,} complete", flush=True)

    saved_fields, saved_rows = read_csv(args.output)
    allowed = {str(item_id) for item_id in product_ids}
    if saved_fields != fields or len(saved_rows) != len(queries):
        raise ValueError("CSV columns or row count are incorrect.")
    if [row["query_id"] for row in saved_rows] != query_ids:
        raise ValueError("CSV query order is incorrect.")
    for row in saved_rows:
        predictions = [row[f"item_id_{rank}"] for rank in range(1, 11)]
        if set(row) != set(fields) or len(set(predictions)) != 10:
            raise ValueError("Malformed row or repeated predictions.")
        if not all(item in allowed for item in predictions):
            raise ValueError("Prediction outside catalog.")

    manifest = {
        "model": MODEL, "model_revision": REVISION, "seed": 42,
        "rrf_k": 20, "weights": [0.5, 0.5], "candidates_per_method": 100,
        "device": args.device, "output_sha256": sha256(args.output),
        "inputs_sha256": {name: sha256(args.data_dir / name)
                          for name in ["catalog.json", "test_queries.json"]},
        "packages": {name: version(name) for name in
                     ["torch", "numpy", "scipy", "bm25s", "sentence-transformers",
                      "transformers", "tokenizers", "huggingface-hub", "safetensors", "tqdm"]},
    }
    differences = None
    if args.reference_csv:
        ref_fields, ref_rows = read_csv(args.reference_csv)
        if ref_fields != fields or len(ref_rows) != len(saved_rows):
            raise ValueError("Reference CSV has different columns or row count.")
        differences = sum(a != b for a, b in zip(saved_rows, ref_rows))
        manifest["reference_sha256"] = sha256(args.reference_csv)
        manifest["different_rows"] = differences

    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Verified {len(saved_rows):,} prediction rows.")
    print(f"Saved: {args.output}")
    print(f"Elapsed: {(time.time() - start) / 60:.1f} minutes")
    if differences is not None:
        print(f"Rows differing from your best submission: {differences}")
        if differences:
            raise RuntimeError("Predictions differ; investigate before claiming exact reproduction.")


if __name__ == "__main__":
    main()
