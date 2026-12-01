"""Load the policy documents, split them into chunks and store them in SQLite.

Chunking strategy: one chunk per "## " section. Policy wordings are already
organised by topic (deductible, exclusions, ...), so a section is a natural unit
and keeps citations readable ("motor.md > Deductible").

Run: python -m app.ingest
"""
import logging
import re
from pathlib import Path

from app import store
from app.config import Settings, get_settings
from app.observability import setup_logging

log = logging.getLogger(__name__)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_markdown(doc_name: str, markdown: str) -> list[dict]:
    product_match = re.search(r"Product code:\s*([A-Z]+)", markdown)
    product = product_match.group(1) if product_match else "UNKNOWN"
    title_match = re.search(r"^# (.+)$", markdown, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else doc_name

    chunks = []
    for section in re.split(r"^## ", markdown, flags=re.MULTILINE)[1:]:
        heading, _, body = section.partition("\n")
        body = " ".join(body.split())
        if not body:
            continue
        chunks.append({
            "id": f"{doc_name}#{slugify(heading)}",
            "doc": doc_name,
            "product": product,
            "heading": heading.strip(),
            # Title + heading are prepended so the chunk makes sense on its own
            "text": f"{title} - {heading.strip()}: {body}",
        })
    return chunks


def load_documents(policies_dir: Path) -> list[dict]:
    chunks = []
    for path in sorted(policies_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    return chunks


def run(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    chunks = load_documents(settings.policies_dir)
    if settings.retriever == "embeddings":
        from langchain_ollama import OllamaEmbeddings

        emb = OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)
        vectors = emb.embed_documents([c["text"] for c in chunks])
        for c, v in zip(chunks, vectors):
            c["embedding"] = v
    conn = store.connect(settings.db_path)
    store.seed(conn)
    store.replace_chunks(conn, chunks)
    log.info("ingested", extra={"fields": {"chunks": len(chunks), "retriever": settings.retriever}})
    return len(chunks)


if __name__ == "__main__":
    setup_logging()
    run()
