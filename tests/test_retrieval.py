from app.ingest import chunk_markdown
from app.retriever import BM25Retriever, EmbeddingRetriever, tokenize
from scripts.eval_retrieval import evaluate

SAMPLE = """# Demo Policy

Product code: HOME.

## Water damage

Covers sudden escape of water.

## Empty section

## Deductible

EUR 200 per claim.
"""


def test_chunking_one_chunk_per_section_and_skips_empty():
    chunks = chunk_markdown("demo.md", SAMPLE)
    assert [c["id"] for c in chunks] == ["demo.md#water-damage", "demo.md#deductible"]
    assert all(c["product"] == "HOME" for c in chunks)
    # title and heading are prepended so a chunk stands on its own
    assert chunks[1]["text"].startswith("Demo Policy - Deductible:")


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the deductible, for HOME?") == ["deductible", "home"]


def test_tokenize_folds_plurals():
    assert tokenize("pipes policies glass") == ["pipe", "policy", "glass"]


def test_bm25_finds_the_right_section(retriever):
    top = retriever.search("glass breakage deductible", k=1)[0]
    assert top.chunk["id"] == "motor.md#deductible"
    assert top.citation == "motor.md > Deductible"


def test_product_filter(retriever):
    hits = retriever.search("deductible", k=5, product="travel")
    assert hits and all(h.chunk["product"] == "TRAVEL" for h in hits)


def test_no_match_returns_empty(retriever):
    assert retriever.search("zzzz qqqq") == []


def test_embedding_retriever_ranks_by_cosine():
    chunks = [
        {"id": "a", "product": "HOME", "text": "a", "embedding": [1.0, 0.0]},
        {"id": "b", "product": "HOME", "text": "b", "embedding": [0.0, 1.0]},
    ]
    r = EmbeddingRetriever(chunks, embed_query=lambda q: [0.1, 0.9])
    assert [h.chunk["id"] for h in r.search("x", k=2)] == ["b", "a"]


def test_retrieval_quality_does_not_regress(retriever):
    """Guards the eval-set score: if a change to chunking or ranking makes
    retrieval worse, this test fails in CI."""
    result = evaluate(retriever, k=3)
    assert result["hit@3"] >= 0.80, result["misses"]
