import pytest
from pydantic import SecretStr

from app import store
from app.config import ROOT, Settings
from app.ingest import load_documents
from app.retriever import BM25Retriever
from app.tools import make_tools


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        db_path=tmp_path / "test.db",
        policies_dir=ROOT / "data" / "policies",
        retriever="bm25",
        api_key=SecretStr("test-key"),
        _env_file=None,
    )


@pytest.fixture
def conn(settings):
    c = store.connect(settings.db_path)
    store.seed(c)
    chunks = load_documents(settings.policies_dir)
    store.replace_chunks(c, chunks)
    yield c
    c.close()


@pytest.fixture
def retriever(conn):
    return BM25Retriever(store.load_chunks(conn))


@pytest.fixture
def tools(conn, retriever):
    return {t.name: t for t in make_tools(conn, retriever)}
