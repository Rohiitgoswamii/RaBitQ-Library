"""Search and evaluate a tiny cosine HNSW index over text embeddings."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rabitqlib import HnswIndex

SENTENCES = [
    "The library lends books and hosts reading groups.",
    "Solar panels convert sunlight into electricity.",
    "Customers can request a refund within thirty days.",
    "The bakery opens early and sells fresh sourdough.",
    "A cyclist wears a helmet while riding to work.",
    "To change your password, open account settings.",
    "A gardener waters tomato plants at dawn.",
    "The airport train leaves every fifteen minutes.",
]
QUERIES = ["How long do I have to ask for a refund?", "Where do I reset my password?"]


def embed(texts, model_name):
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        if exc.name != "sentence_transformers":
            raise
        raise SystemExit(
            "Install sentence-transformers to embed text, or pass --embeddings "
            "to load an existing NumPy array."
        ) from None
    return SentenceTransformer(model_name).encode(texts)


def search(index_path, data, queries, k):
    index = HnswIndex(data.shape[1], metric="cosine", num_clusters=1, M=8, seed=7)
    index.add(data, num_threads=1)
    index.save(str(index_path))
    loaded = HnswIndex.load(str(index_path))
    return loaded.search(queries, k=k, ef_search=max(k, 32), num_threads=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument(
        "--embeddings",
        type=Path,
        help=".npy matrix containing corpus rows first, then query rows",
    )
    parser.add_argument(
        "--corpus", type=Path, help="UTF-8 file with one sentence per line"
    )
    parser.add_argument("--query", action="append", help="Query text (can be repeated)")
    parser.add_argument(
        "--index", type=Path, help="Output index path (default: temporary)"
    )
    parser.add_argument("-k", type=int, default=3, help="Number of results per query")
    args = parser.parse_args()
    sentences = (
        args.corpus.read_text(encoding="utf-8").splitlines()
        if args.corpus
        else SENTENCES
    )
    queries = args.query if args.query else QUERIES
    if not 1 <= args.k <= len(sentences):
        parser.error("k must be between 1 and the number of sentences")
    texts = sentences + queries
    vectors = (
        np.load(args.embeddings, allow_pickle=False)
        if args.embeddings
        else embed(texts, args.model)
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
        parser.error(f"expected an embedding matrix with {len(texts)} rows")
    vectors64 = vectors.astype(np.float64)
    norms = np.linalg.norm(vectors64, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        parser.error("cosine search requires finite, nonzero embeddings")

    data, query_vectors = np.split(vectors, [len(sentences)])
    if args.index:
        ids, distances = search(args.index, data, query_vectors, args.k)
    else:
        with TemporaryDirectory() as temp:
            ids, distances = search(
                Path(temp) / "texts.index", data, query_vectors, args.k
            )

    # Use exact cosine on the original vectors, independent of the HNSW index.
    unit_vectors = vectors64 / norms
    exact_data, exact_queries = np.split(unit_vectors, [len(sentences)])
    truth = np.argsort(-(exact_queries @ exact_data.T), axis=1, kind="stable")[
        :, : args.k
    ]
    hits = 0
    for query, row_ids, row_distances, exact_ids in zip(
        queries, ids, distances, truth, strict=True
    ):
        print(f"Query: {query}")
        valid_ids = set()
        for row_id, distance in zip(row_ids, row_distances, strict=True):
            if 0 <= row_id < len(sentences):
                valid_ids.add(row_id)
                print(f"  similarity={1 - distance:.4f}  {sentences[row_id]}")
        hits += len(valid_ids.intersection(exact_ids))
    print(
        f"Recall@{args.k} against exact NumPy search: {hits / (len(queries) * args.k):.4f}"
    )


if __name__ == "__main__":
    main()
