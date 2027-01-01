import pytest

from memory_store.embeddings import EmbedderUnavailable, EmbeddingClient


@pytest.fixture
def clock(monkeypatch):
    times = iter([10.0, 12.0] * 10)
    sleeps = []
    monkeypatch.setattr("memory_store.embeddings.time.monotonic", lambda: next(times))
    monkeypatch.setattr("memory_store.embeddings.time.sleep", sleeps.append)
    monkeypatch.setattr(EmbeddingClient, "_fetch", lambda self, text: [1.0] * 8)
    return sleeps


def client(monkeypatch, factor="1", maximum="10", url="http://embedding"):
    monkeypatch.setenv("EMBEDDING_INDEX_PAUSE_FACTOR", factor)
    monkeypatch.setenv("EMBEDDING_INDEX_PAUSE_MAX_SECONDS", maximum)
    return EmbeddingClient(url, dimensions=8)


def test_default_off(monkeypatch, clock):
    monkeypatch.delenv("EMBEDDING_INDEX_PAUSE_FACTOR", raising=False)
    monkeypatch.delenv("EMBEDDING_INDEX_PAUSE_MAX_SECONDS", raising=False)
    EmbeddingClient("http://embedding", dimensions=8).embed("x")
    assert clock == []


def test_proportional_and_cap(monkeypatch, clock):
    client(monkeypatch, "0.5").embed("x")
    client(monkeypatch, "5", "3").embed("x")
    assert clock == [1, 3]


def test_query_and_hash_do_not_pause(monkeypatch, clock):
    client(monkeypatch).embed_query("x")
    client(monkeypatch, url=None).embed("x")
    assert clock == []


@pytest.mark.parametrize("value", ["invalid", "-1", "nan", "inf", "-inf"])
@pytest.mark.parametrize("setting", ["factor", "maximum"])
def test_invalid_settings(monkeypatch, clock, value, setting):
    args = {setting: value}
    client(monkeypatch, **args).embed("x")
    assert clock == []


def test_failures_and_retries_have_no_extra_pause(monkeypatch, clock):
    def fail(self, text):
        raise OSError()

    monkeypatch.setattr(EmbeddingClient, "_fetch", fail)
    with pytest.raises(EmbedderUnavailable):
        client(monkeypatch).embed("x")
    assert clock == [0.5, 1.0]


def test_success_after_retry_has_no_extra_pause(monkeypatch, clock):
    attempts = iter([False, True])

    def fetch(self, text):
        if not next(attempts):
            raise OSError()
        return [1.0] * 8

    monkeypatch.setattr(EmbeddingClient, "_fetch", fetch)
    client(monkeypatch).embed("x")
    assert clock == [0.5]


def test_no_pause_when_no_time_elapsed(monkeypatch, clock):
    monkeypatch.setattr("memory_store.embeddings.time.monotonic", lambda: 10.0)
    client(monkeypatch).embed("x")
    assert clock == []
