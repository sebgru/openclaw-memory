import pytest

from memory_store import nimble, rerank_policy

ENV = (
    "RERANK_SOURCE_MARGIN",
    "RERANK_ANSWER_MIN_SCORE",
    "RERANK_TRANSCRIPT_ECHO_GUARD",
    "RERANK_TRANSCRIPT_ECHO_PENALTY",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV + ("NIMBLE_RERANK_EXACT_TRANSCRIPTS",):
        monkeypatch.delenv(name, raising=False)


def row(name, source, exact=False):
    return {"text": name, "source": source, "exact_match": exact, "fusion_debug": {}}


def names(rows):
    return [r["text"] for r in rows]


def run(monkeypatch, rows, scores):
    monkeypatch.setattr(nimble, "settings", lambda: ("http://x", 1, 15))
    monkeypatch.setattr(nimble, "_skip_until", 0)
    monkeypatch.setattr(
        nimble, "_score_all", lambda e, d, q, items: [scores[i["text"]] for i in items]
    )
    return names(nimble.rerank("q", rows))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 0.10),
        ("", 0.10),
        ("0", 0.0),
        ("off", 0.0),
        ("0.05", 0.05),
        ("9", 0.5),
        ("-1", 0.0),
        ("nan", 0.10),
        ("x", 0.10),
    ],
)
def test_margin_parsing(monkeypatch, raw, expected):
    if raw is not None:
        monkeypatch.setenv("RERANK_SOURCE_MARGIN", raw)
    assert rerank_policy.source_margin() == expected


def test_guard_switch(monkeypatch):
    assert rerank_policy.echo_guard_enabled()
    for off in ("0", "false", "off", "no"):
        monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_GUARD", off)
        assert not rerank_policy.echo_guard_enabled()


def test_source_beats_conversation_within_margin(monkeypatch):
    rows = [row("conv", "archive"), row("mem", "memory")]
    assert run(monkeypatch, rows, {"conv": 0.85, "mem": 0.80}) == ["mem", "conv"]


def test_conversation_outside_margin_still_wins(monkeypatch):
    rows = [row("mem", "memory"), row("conv", "session")]
    assert run(monkeypatch, rows, {"conv": 0.85, "mem": 0.70}) == ["conv", "mem"]


def test_margin_applies_to_documents_and_artifacts(monkeypatch):
    rows = [row("conv", "archive"), row("doc", "document"), row("art", "artifact")]
    out = run(monkeypatch, rows, {"conv": 0.6, "doc": 0.55, "art": 0.52})
    assert out == ["doc", "art", "conv"]


def test_answer_bearing_conversation_is_not_demoted(monkeypatch):
    rows = [row("mem", "memory"), row("conv", "archive")]
    # Both clear the guard threshold; the conversation row gets the margin too.
    assert run(monkeypatch, rows, {"conv": 0.97, "mem": 0.93}) == ["conv", "mem"]
    monkeypatch.setenv("RERANK_ANSWER_MIN_SCORE", "0.99")
    assert run(monkeypatch, rows, {"conv": 0.97, "mem": 0.93}) == ["mem", "conv"]


def test_echo_is_never_answer_bearing(monkeypatch):
    rows = [row("echo", "archive", exact=True), row("mem", "memory")]
    for guard in ("1", "0"):
        monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_GUARD", guard)
        monkeypatch.setenv("NIMBLE_RERANK_EXACT_TRANSCRIPTS", "1")
        monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_PENALTY", "0")
        assert not rerank_policy.answer_bearing(rows[0], 0.99)
        assert run(monkeypatch, rows, {"echo": 0.97, "mem": 0.93}) == ["mem", "echo"]


def test_unscored_rows_are_unchanged():
    rows = [row("echo", "archive", exact=True), row("doc", "document")]
    assert rerank_policy.effective_scores(rows, [-1.0, nimble.DEMOTED_SCORE]) == [-1.0, -1.0]


def test_echo_penalty_without_margin(monkeypatch):
    monkeypatch.setenv("RERANK_SOURCE_MARGIN", "0")
    rows = [row("other", "archive"), row("echo", "archive", exact=True), row("mem", "memory")]
    out = run(monkeypatch, rows, {"other": 0.85, "echo": 0.9, "mem": 0.82})
    assert out == ["other", "mem", "echo"]
    assert rows[1]["fusion_debug"] == {"rerank_score": 0.9, "rerank_effective": 0.8}


def test_source_beats_echo_within_margin_plus_penalty(monkeypatch):
    rows = [row("echo", "session", exact=True), row("mem", "memory")]
    assert run(monkeypatch, rows, {"echo": 0.99, "mem": 0.80}) == ["mem", "echo"]
    assert run(monkeypatch, rows, {"echo": 0.99, "mem": 0.78}) == ["echo", "mem"]


def test_penalty_parsing(monkeypatch):
    assert rerank_policy.echo_penalty() == 0.10
    monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_PENALTY", "0.2")
    assert rerank_policy.echo_penalty() == 0.2
    monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_GUARD", "off")
    assert rerank_policy.echo_penalty() == 0.0


def test_echo_is_reranked_not_pinned_but_source_exact_stays_pinned(monkeypatch):
    rows = [
        row("a", "archive"),
        row("echo", "session", exact=True),
        row("doc", "document", exact=True),
    ]
    out = run(monkeypatch, rows, {"a": 0.9, "echo": 0.1})
    assert out == ["doc", "a", "echo"]


def test_rollback_switches_reproduce_plain_score_order(monkeypatch):
    monkeypatch.setenv("RERANK_SOURCE_MARGIN", "0")
    monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_GUARD", "0")
    monkeypatch.setenv("NIMBLE_RERANK_EXACT_TRANSCRIPTS", "1")
    rows = [
        row("m1", "memory"),
        row("c1", "archive"),
        row("e1", "archive", exact=True),
        row("d1", "document"),
        row("s1", "session"),
        row("m2", "memory"),
    ]
    scores = {"m1": 0.3, "c1": 0.95, "e1": 0.99, "d1": 0.95, "s1": 0.1, "m2": 0.3}
    expected = sorted(names(rows), key=lambda n: (-scores[n], names(rows).index(n)))
    assert run(monkeypatch, rows, scores) == expected


def test_policy_without_fusion_debug_rows():
    rows = [{"text": "c", "source": "archive"}, {"text": "m", "source": "memory"}]
    assert names(rerank_policy.order(rows, [0.5, 0.45])) == ["m", "c"]
