import tempfile

import pytest
from fastapi.testclient import TestClient

from sdlc.agents.coordinator import Coordinator
from sdlc.config import Settings
from sdlc.rag import embeddings


class FixtureEmbedder(embeddings.Embedder):
    """Deterministic embeddings for offline tests, never selected by the application."""

    def __init__(self, dimensions=4096):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dimensions = dimensions
        self.encoder = HashingVectorizer(n_features=dimensions, ngram_range=(1, 2), alternate_sign=False,
                                         norm="l2", stop_words="english")

    @property
    def signature(self):
        return {"backend": "test", "model": "offline-fixture", "dimensions": self.dimensions}

    def embed(self, texts):
        return self.encoder.transform(texts).toarray().astype("float32")


def fixture_model(model, revision, batch_size):
    dimensions = int(model.removeprefix("test-dim-")) if model.startswith("test-dim-") else 4096
    return FixtureEmbedder(dimensions)


def offline_cli():
    from cli import main

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(embeddings, "_sbert_embedder", fixture_model)
        main()


@pytest.fixture(autouse=True)
def use_offline_test_embeddings(monkeypatch):
    monkeypatch.setenv("HUGGINGFACE_EMBEDDING_MODEL", "test-dim-4096")
    monkeypatch.setattr(embeddings, "_sbert_embedder", fixture_model)


@pytest.fixture
def coord(tmp_path):
    c = Coordinator(Settings(data_dir=tmp_path, llm_provider="mock"))
    c.ingest_file("sample_docs/sample_brd.md", "BRD")
    return c


@pytest.fixture
def anonymous(coord, monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    from sdlc import api
    monkeypatch.setattr(api, "coord", coord)
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def client(anonymous):
    login = anonymous.post("/auth/signup", json={"username": "teacher", "password": "lesson-secret"})
    assert login.status_code == 201
    anonymous.headers["Authorization"] = "Bearer " + login.json()["access_token"]
    return anonymous

