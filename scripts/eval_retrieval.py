"""Measure retrieval quality on the labelled question set.

Metrics:
- hit@k: share of questions whose expected section is in the top k results
- MRR:   mean reciprocal rank of the expected section (1.0 = always first)

Run: python -m scripts.eval_retrieval [--k 3]
"""
import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.ingest import load_documents
from app.retriever import BM25Retriever, build_retriever

EVAL_FILE = Path(__file__).resolve().parent.parent / "data" / "eval" / "retrieval_eval.jsonl"


def evaluate(retriever, k: int = 3) -> dict:
    rows = [json.loads(line) for line in EVAL_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    hits, rr, misses = 0, 0.0, []
    for row in rows:
        ranked = [h.chunk["id"] for h in retriever.search(row["question"], k=10)]
        rank = ranked.index(row["expected"]) + 1 if row["expected"] in ranked else None
        if rank and rank <= k:
            hits += 1
        else:
            misses.append({"question": row["question"], "expected": row["expected"], "got": ranked[:k]})
        rr += 1 / rank if rank else 0
    return {"n": len(rows), f"hit@{k}": round(hits / len(rows), 3), "mrr": round(rr / len(rows), 3), "misses": misses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--embeddings", action="store_true", help="use the Ollama embedding retriever")
    args = parser.parse_args()
    settings = get_settings()
    chunks = load_documents(settings.policies_dir)
    if args.embeddings:
        from app import store

        settings.retriever = "embeddings"
        chunks = store.load_chunks(store.connect(settings.db_path))
        retriever = build_retriever(settings, chunks)
    else:
        retriever = BM25Retriever(chunks)
    print(json.dumps(evaluate(retriever, args.k), indent=2))
