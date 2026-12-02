"""Invented fixtures only: local translation boundaries and unpinned mail fusion."""

import io
import json
import threading
import time

import pytest

from memory_store import mail_dual as dual


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in (
        "MAIL_DUAL_LANGUAGE",
        "MAIL_TRANSLATE_URL",
        "MAIL_TRANSLATE_TIMEOUT",
        "MAIL_TRANSLATE_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(dual, "_slots", threading.BoundedSemaphore(2))


def enable(monkeypatch):
    monkeypatch.setenv("MAIL_DUAL_LANGUAGE", "true")


def test_settings_default_off_and_local(monkeypatch):
    assert dual.settings() is None
    enable(monkeypatch)
    assert dual.settings() == ("http://ollama-rerank:11434/api/chat", "qwen2.5vl:3b", 1.5)
    monkeypatch.setenv("MAIL_TRANSLATE_TIMEOUT", "8")
    assert dual.settings()[2] == 1.5
    monkeypatch.setenv("MAIL_TRANSLATE_URL", "http://127.0.0.1:11434/")
    assert dual.settings()
    monkeypatch.setenv("MAIL_TRANSLATE_URL", "http://[::1]:11434")
    assert dual.settings()


@pytest.mark.parametrize(
    "url",
    [
        "https://ollama-rerank:11434",
        "http://cloud.example.invalid",
        "http://10.0.0.2:11434",
        "http://user@localhost",
        "http://user:pass@localhost",
        "http://localhost/?secret=1",
        "http://localhost/#fragment",
        "http://localhost/api",
        "file:///tmp/model",
        "http://ollama-rerank.evil.invalid",
        "http://[broken",
        "http://localhost:invalid",
    ],
)
def test_nonlocal_and_ambiguous_urls_rejected(monkeypatch, url):
    enable(monkeypatch)
    monkeypatch.setenv("MAIL_TRANSLATE_URL", url)
    assert dual.settings() is None


@pytest.mark.parametrize("value", ["bad", "nan", "inf", "-1", "0"])
def test_invalid_deadline(monkeypatch, value):
    enable(monkeypatch)
    monkeypatch.setenv("MAIL_TRANSLATE_TIMEOUT", value)
    assert dual.settings() is None


@pytest.mark.parametrize("value", ["", "remote:cloud", "remote:120b-cloud"])
def test_invalid_model(monkeypatch, value):
    enable(monkeypatch)
    monkeypatch.setenv("MAIL_TRANSLATE_MODEL", value)
    assert dual.settings() is None


def test_no_redirect():
    with pytest.raises(ValueError, match="redirect"):
        dual.NoRedirect().redirect_request(None, None, 302, "", {}, "http://cloud.example.invalid")


def test_request_contract_and_no_proxy(monkeypatch):
    captured = {}

    class Opener:
        def open(self, request, timeout):
            captured.update(payload=json.loads(request.data), timeout=timeout, url=request.full_url)
            return io.BytesIO(
                json.dumps(
                    {
                        "done": True,
                        "message": {"content": "Wo ist die Rechnung?"},
                    }
                ).encode()
            )

    def build(*handlers):
        assert handlers[0].proxies == {}
        assert isinstance(handlers[1], dual.NoRedirect)
        return Opener()

    monkeypatch.setattr(dual.urllib.request, "build_opener", build)
    enable(monkeypatch)
    assert dual.translate("Where is the invoice?") == "Wo ist die Rechnung?"
    assert captured["payload"]["messages"][1]["content"] == "Where is the invoice?"
    assert (
        "English email search query into concise, idiomatic German"
        in captured["payload"]["messages"][0]["content"]
    )
    assert captured["timeout"] == 1.5
    assert captured["url"] == "http://ollama-rerank:11434/api/chat"


@pytest.mark.parametrize(
    "response",
    [
        b"x" * (dual.MAX_RESPONSE_BYTES + 1),
        b"not json",
        json.dumps({"done": False}).encode(),
        json.dumps({"done": True, "done_reason": "length"}).encode(),
        *[
            json.dumps({"done": True, "message": {"content": item}}).encode()
            for item in [42, " ", "x" * 3001, "Where is the invoice?"]
        ],
    ],
)
def test_malformed_model_output_fails_safe(monkeypatch, response):
    class Opener:
        def open(self, *args, **kwargs):
            return io.BytesIO(response)

    monkeypatch.setattr(dual.urllib.request, "build_opener", lambda *a: Opener())
    enable(monkeypatch)
    assert dual.translate("Where is the invoice?") is None


def test_ambiguous_language_classification_and_de_direction(monkeypatch):
    enable(monkeypatch)
    replies = iter(["en", "Garantie", "Warranty for the lamp"])
    prompts = []

    def chat(query, prompt, *args, **kwargs):
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr(dual, "_chat", chat)
    assert dual.translate("warranty") == "Garantie"
    assert dual.translate("Garantie für die Lampe") == "Warranty for the lamp"
    assert prompts[0] == dual.DETECT_PROMPT
    assert "English email search query into concise, idiomatic German" in prompts[1]
    assert "German email search query into concise, idiomatic English" in prompts[2]
    monkeypatch.setattr(dual, "_chat", lambda *a, **k: "other")
    assert dual.translate("warranty") is None


def test_existing_detector_query_threshold():
    assert dual.detect_language("the invoice") == "other"
    assert dual.detect_language("the invoice", min_stopword_hits=1) == "en"
    assert dual.detect_language("die Rechnung", min_stopword_hits=1) == "de"


def test_timeout_and_bounded_concurrency(monkeypatch):
    enable(monkeypatch)
    monkeypatch.setenv("MAIL_TRANSLATE_TIMEOUT", "0.01")
    started = threading.Event()
    release = threading.Event()

    def request(*args):
        started.set()
        release.wait(2)
        return "Rechnung"

    monkeypatch.setattr(dual, "_request", request)
    t = time.monotonic()
    assert dual.translate("invoice") is None
    assert started.is_set() and time.monotonic() - t < 0.5
    # The timed-out worker still owns its slot, limiting outstanding HTTP work.
    assert dual._slots.acquire(blocking=False)
    assert dual.translate("invoice") is None
    dual._slots.release()
    release.set()


def test_disabled_invalid_and_exception(monkeypatch):
    assert dual.translate("invoice") is None
    enable(monkeypatch)
    assert dual.translate("") is None
    assert dual.translate("x" * 2001) is None
    monkeypatch.setattr(dual, "_request", lambda *a: (_ for _ in ()).throw(OSError("offline")))
    assert dual.translate("invoice") is None


def row(path, chunk=1):
    return {"path": path, "id": f"{path}-{chunk}", "text": "invented", "line": chunk}


def test_rrf_unpinned_dedupes_and_keeps_original_row():
    original = [row("a"), row("a", 2), row("b"), row("c")]
    translated = [row("c", 4), row("c", 5), row("d"), row("b", 2)]
    results = dual.merge(original, translated)
    assert [r["path"] for r in results] == ["c", "b", "a", "d"]
    assert results[0] is original[-1]
    assert dual.merge([], translated)[0] is translated[0]
    assert dual.merge(original, []) == [original[0], original[2], original[3]]
    assert dual.merge([], []) == []


@pytest.mark.parametrize(
    "translation,fail_aux,degraded_aux",
    [
        (None, False, False),
        ("Rechnung", True, False),
        ("Rechnung", False, False),
        ("Rechnung", False, True),
    ],
)
def test_mail_integration_preserves_original_and_fallback(
    tmp_path, monkeypatch, translation, fail_aux, degraded_aux
):
    from memory_store import server
    from memory_store.sqlite_store import SQLiteStore

    mail = SQLiteStore(str(tmp_path / "mail.sqlite"))
    monkeypatch.setattr(server, "mail_store", mail)
    monkeypatch.setattr(server, "mail_vector_store", None)
    monkeypatch.setattr(server, "translate_mail_query", lambda q: translation)
    calls = []

    def search(query, *args):
        calls.append(query)
        server._search_state.lexical_fallback = (
            query != "Invoice original unchanged" and degraded_aux
        )
        if query != "Invoice original unchanged":
            if fail_aux:
                raise RuntimeError("auxiliary backend down")
            return [row("translated"), row("original-2")]
        return [row("original-1"), row("original-2"), row("original-3")]

    monkeypatch.setattr(server, "hybrid_search", search)
    try:
        results, warnings, coverage, degraded = server.unified_search_with_coverage(
            "Invoice original unchanged", 3, "mail"
        )
        assert calls == (
            ["Invoice original unchanged", translation]
            if translation
            else ["Invoice original unchanged"]
        )
        assert results[0]["path"] == (
            "original-2" if translation and not fail_aux and not degraded_aux else "original-1"
        )
        assert len({r["path"] for r in results}) == 3
        assert server._search_state.lexical_fallback is False
        assert coverage["mail"] == "searched"
        if translation is None or fail_aux or degraded_aux:
            assert [r["path"] for r in results] == ["original-1", "original-2", "original-3"]
    finally:
        mail.close()


def test_worker_start_failure_fails_safe_and_releases_slot(monkeypatch):
    enable(monkeypatch)

    def fail(self):
        raise RuntimeError("cannot start worker")

    monkeypatch.setattr(dual.threading.Thread, "start", fail)
    assert dual.translate("the invoice") is None
    assert dual._slots.acquire(blocking=False)
    assert dual._slots.acquire(blocking=False)


def test_empty_mail_results_stay_empty(tmp_path, monkeypatch):
    from memory_store import server
    from memory_store.sqlite_store import SQLiteStore

    mail = SQLiteStore(str(tmp_path / "empty-mail.sqlite"))
    monkeypatch.setattr(server, "mail_store", mail)
    monkeypatch.setattr(server, "mail_vector_store", None)
    monkeypatch.setattr(server, "hybrid_search", lambda *a: [])
    monkeypatch.setattr(server, "translate_mail_query", lambda q: "erfunden")
    try:
        results, _, coverage, _ = server.unified_search_with_coverage(
            "invented no match", 3, "mail"
        )
        assert results == [] and coverage["mail"] == "searched"
    finally:
        mail.close()


def test_translation_wrapper_exception_preserves_original(tmp_path, monkeypatch):
    from memory_store import server
    from memory_store.sqlite_store import SQLiteStore

    mail = SQLiteStore(str(tmp_path / "wrapper-failure.sqlite"))
    monkeypatch.setattr(server, "mail_store", mail)
    monkeypatch.setattr(server, "mail_vector_store", None)
    monkeypatch.setattr(server, "hybrid_search", lambda *a: [row("original")])

    def fail(query):
        raise RuntimeError("unexpected translator failure")

    monkeypatch.setattr(server, "translate_mail_query", fail)
    try:
        results, _, coverage, _ = server.unified_search_with_coverage("the invoice", 3, "mail")
        assert [r["path"] for r in results] == ["original"]
        assert coverage["mail"] == "searched"
    finally:
        mail.close()


def test_unpinned_fusion_recovers_cross_list_candidate_outside_original_top_two():
    original = [row("original-1"), row("original-2"), row("original-3"), row("shared")]
    translated = [row("translation-1"), row("translation-2"), row("shared", 2)]
    results = dual.merge(original, translated)
    assert results[0] is original[-1]
    assert [r["path"] for r in results[:3]] == ["shared", "original-1", "translation-1"]
    # Original #3 is eligible for fusion, but not guaranteed a protected slot.
    assert {r["path"] for r in results} == {r["path"] for r in original + translated}
    # No translation still preserves every original rank, including original #3.
    assert dual.merge(original, []) == original
