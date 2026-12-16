"""Authoritative-source prior (AUTHORITY_PRIOR; synthetic fixtures and fact sources only)."""

import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store import authority, crosslingual, server

PREFIXES = ("AUTHORITY_", "PERSONAL_DETECT_", "PERSONAL_FACT_", "NIMBLE_", "UNIFIED_FUSION")
CLEAN_ENV = {k: v for k, v in os.environ.items() if not k.startswith(PREFIXES)}
PERSONAL = {"paths": ["PROFILE.md", "NOTES.md"], "rank": 3}


def row(path, line=1, score=10.0):
    return {"id": f"{path}:{line}", "path": path, "line": line, "heading": "H", "score": score}


def paths(rows):
    return [r["path"] for r in rows]


@pytest.fixture
def env():
    with patch.dict(os.environ, CLEAN_ENV, clear=True):
        yield os.environ


SOURCES = [
    {
        "subject": "person:owner",
        "names": ["Avery Linden"],
        "documents": ["docs/id-card.md"],
        "curated": ["notes/registry.md", "PROFILE.md"],
    },
    {"subject": "person:alex", "names": ["Alex Linden"], "documents": ["docs/alex-birth.md"]},
]


@pytest.fixture
def facts():
    """Synthetic fact-derived sources; restores the server's provider afterwards."""
    authority.set_sources_provider(lambda: SOURCES)
    yield
    authority.set_sources_provider(server._fact_authority_sources)


def test_settings_off_by_default(env):
    assert not authority.enabled()
    assert authority.settings("my date of birth", PERSONAL) is None


def test_settings_defaults_and_no_path_configuration(env):
    # Removed variable: extra authoritative paths can no longer come from config.
    env.update(AUTHORITY_PRIOR="1", AUTHORITY_PRIOR_PATHS="facts/owner.md")
    s = authority.settings("what is my date of birth", PERSONAL)
    assert s == {
        "paths": ["PROFILE.md", "NOTES.md"],
        "curated_paths": [],
        "doc_paths": [],
        "rank": 1,
        "max": 1,
        "pool": 5,
    }
    assert authority.settings("x", None) is None


def test_settings_numbers_and_pool_switch(env):
    env.update(
        AUTHORITY_PRIOR="on",
        AUTHORITY_PRIOR_RANK="2",
        AUTHORITY_PRIOR_MAX="bad",
        AUTHORITY_PRIOR_POOL="0",
    )
    s = authority.settings("q", PERSONAL)
    assert (s["rank"], s["max"], s["pool"]) == (2, 1, 1)
    env["AUTHORITY_RERANK_POOL"] = "0"
    assert authority.settings("q", PERSONAL)["pool"] == 0


def test_settings_none_without_paths(env):
    env["AUTHORITY_PRIOR"] = "1"
    assert authority.settings("q", {"paths": [], "rank": 3}) is None


def test_doc_paths_come_from_facts_for_the_targeted_person(env, facts):
    env["AUTHORITY_PRIOR"] = "1"
    with patch.object(crosslingual, "personal_names", return_value=frozenset({"alex"})):
        mine = authority.settings("where is my place of birth", PERSONAL)
        family = authority.settings("my wife's place of birth", PERSONAL)
        named = authority.settings("my question about alex's birthday", PERSONAL)
        owner = authority.settings("Avery date of birth", PERSONAL)
        owner_family = authority.settings("Avery's wife date of birth", PERSONAL)
        shared = authority.settings("Linden birthdays", PERSONAL)
        both = authority.settings("Avery and Alex birthdays", PERSONAL)
        plain = authority.settings("place of birth", PERSONAL)
    assert mine["doc_paths"] == owner["doc_paths"] == ["docs/id-card.md"]
    assert "docs/id-card.md" in mine["paths"]
    assert named["doc_paths"] == ["docs/alex-birth.md"]
    assert "docs/id-card.md" not in named["paths"]
    for s in (family, owner_family, shared, both, plain):
        assert s["doc_paths"] == []
        assert "docs/id-card.md" not in s["paths"]


def test_curated_paths_come_from_facts_for_the_targeted_person(env, facts):
    env["AUTHORITY_PRIOR"] = "1"
    with patch.object(crosslingual, "personal_names", return_value=frozenset({"alex"})):
        mine = authority.settings("where is my place of birth", PERSONAL)
        named = authority.settings("my question about alex's birthday", PERSONAL)
        family = authority.settings("my wife's place of birth", PERSONAL)
        assert authority.curated_paths("my place of birth") == ["notes/registry.md", "PROFILE.md"]
    # Generic files first, then fact-derived curated files (deduplicated), then documents.
    assert mine["paths"] == ["PROFILE.md", "NOTES.md", "notes/registry.md", "docs/id-card.md"]
    assert mine["curated_paths"] == ["notes/registry.md", "PROFILE.md"]
    assert named["curated_paths"] == []
    assert named["paths"] == ["PROFILE.md", "NOTES.md", "docs/alex-birth.md"]
    assert family["curated_paths"] == []
    assert "notes/registry.md" not in family["paths"]


def test_sources_cache_ttl_invalidate_and_failure(env):
    calls = []

    def provider():
        calls.append(1)
        return [
            {
                "subject": "person:owner",
                "names": [],
                "documents": ["a.md", "a.md"],
                "curated": ["c.md", "c.md"],
            }
        ]

    try:
        authority.set_sources_provider(None)
        assert authority.sources() == []
        authority.set_sources_provider(provider)
        with patch.object(authority.time, "monotonic", return_value=1000.0):
            first = authority.sources()
            authority.sources()
        assert first == [
            {"subject": "person:owner", "names": [], "documents": ["a.md"], "curated": ["c.md"]}
        ]
        assert len(calls) == 1
        with patch.object(authority.time, "monotonic", return_value=1000.0 + authority._TTL):
            authority.sources()
        assert len(calls) == 2
        authority.invalidate()
        authority.sources()
        assert len(calls) == 3

        def fail():
            raise RuntimeError("fact store unavailable")

        authority.set_sources_provider(fail)
        assert authority.sources() == []
        assert authority.document_paths("my passport") == []
        assert authority.curated_paths("my passport") == []
    finally:
        authority.set_sources_provider(server._fact_authority_sources)


def test_owner_targeted_handles_possessives_and_german(env):
    with patch.object(crosslingual, "personal_names", return_value=frozenset()):
        assert crosslingual.owner_targeted("Wo ist mein Geburtsort?")
        assert crosslingual.owner_targeted("me's file")
        assert not crosslingual.owner_targeted("our place of birth")


SETTINGS = {"paths": ["PROFILE.md", "NOTES.md"], "doc_paths": [], "rank": 1, "max": 1, "pool": 5}


def test_lift_moves_first_authoritative_row_to_rank():
    rows = [row("a.md"), row("b.md"), row("PROFILE.md", 4), row("PROFILE.md", 9), row("NOTES.md")]
    out = authority.lift(rows, SETTINGS)
    assert paths(out) == ["PROFILE.md", "a.md", "b.md", "PROFILE.md", "NOTES.md"]
    assert out[0]["fusion_debug"]["authority_prior"] == {"from_rank": 3, "to_rank": 1}
    assert len(out) == len(rows)


def test_lift_max_places_after_already_high_rows():
    rows = [row("PROFILE.md"), row("a.md"), row("b.md"), row("NOTES.md")]
    out = authority.lift(rows, dict(SETTINGS, max=2, rank=1))
    assert paths(out) == ["PROFILE.md", "NOTES.md", "a.md", "b.md"]
    assert "fusion_debug" not in out[0]
    assert out[1]["fusion_debug"]["authority_prior"]["to_rank"] == 2


def test_lift_noops():
    rows = [row("PROFILE.md"), row("a.md")]
    assert authority.lift(rows, None) is rows
    assert authority.lift(rows, SETTINGS) is rows
    other = [row("a.md"), row("b.md")]
    assert authority.lift(other, SETTINGS) is other


def test_into_rerank_pool_moves_rows_below_window_to_tail():
    rows = [row(f"r{i}.md") for i in range(6)] + [row("PROFILE.md"), row("NOTES.md")]
    out = authority.into_rerank_pool(rows, SETTINGS, 4)
    assert paths(out)[:4] == ["r0.md", "r1.md", "PROFILE.md", "NOTES.md"]
    assert sorted(paths(out)) == sorted(paths(rows))
    assert out[2]["fusion_debug"]["authority_pool_from"] == 7


def test_into_rerank_pool_caps_at_half_window_and_noops():
    rows = [row(f"r{i}.md") for i in range(4)] + [row("PROFILE.md"), row("NOTES.md")]
    out = authority.into_rerank_pool(rows, SETTINGS, 2)
    assert paths(out)[:2] == ["r0.md", "PROFILE.md"]
    assert authority.into_rerank_pool(rows, None, 4) is rows
    assert authority.into_rerank_pool(rows, dict(SETTINGS, pool=0), 4) is rows
    assert authority.into_rerank_pool(rows, SETTINGS, 1) is rows
    inside = [row("PROFILE.md"), row("a.md")]
    assert authority.into_rerank_pool(inside, SETTINGS, 4) is inside


def test_authority_candidates_append_missing_docs_below_floor():
    rows = [row("a.md", score=5.0), row("docs/present.md", score=2.0)]
    fetched = [row("docs/id.md", 3, 50.0), row("docs/id.md", 8, 40.0)]
    with patch.object(server, "_lexical_pass", return_value=fetched) as fetch:
        out = server._with_authority_candidates(
            rows, "my id", None, Mock(), ["docs/present.md", "docs/id.md"]
        )
    assert fetch.call_args.kwargs["paths"] == ["docs/id.md"]
    assert fetch.call_args.kwargs["engine"] == "authority"
    assert paths(out) == ["a.md", "docs/present.md", "docs/id.md"]
    assert out[-1]["score"] == 2.0


def test_authority_candidates_skip_and_failure():
    rows = [row("docs/id.md")]
    with patch.object(server, "_lexical_pass") as fetch:
        assert server._with_authority_candidates(rows, "q", None, Mock(), ["docs/id.md"]) is rows
    fetch.assert_not_called()
    with patch.object(server, "_lexical_pass", side_effect=RuntimeError("down")):
        assert server._with_authority_candidates([], "q", None, Mock(), ["docs/id.md"]) == []


def _unified(env_extra, query="what is my date of birth", nimble=None):
    main, documents = object(), object()

    def hybrid(q, limit, selected, vector):
        if selected is main:
            return [row(f"n{i}.md", score=10 - i) for i in range(5)] + [row("USER.md", 2, 1.0)]
        return [row("d0.md")]

    def lexical(*args, **kwargs):
        return [row("docs/id.md", 4, 0.5)] if kwargs.get("engine") == "authority" else []

    rerank = nimble or (lambda q, rows: rows)
    with (
        patch.dict(
            os.environ, {**CLEAN_ENV, "UNIFIED_FUSION_MODE": "rrf", **env_extra}, clear=True
        ),
        patch.object(server, "store", main),
        patch.object(server, "archive_store", None),
        patch.object(server, "documents_store", documents),
        patch.object(server, "hybrid_search", side_effect=hybrid),
        patch.object(server, "_lexical_pass", side_effect=lexical),
        patch.object(server, "nimble_settings", return_value=("http://x", 1.0, 3)),
        patch.object(server, "nimble_rerank", side_effect=rerank) as reranker,
        patch.object(crosslingual, "personal_names", return_value=frozenset()),
    ):
        results = server.unified_search_with_coverage(query, 20, "all", "tool", debug=True)[0]
        state = dict(server._search_state.personal_fact)
    return results, state, reranker


def test_unified_search_flag_off_is_unchanged():
    on_off = {"NIMBLE_RERANK_STAGE": "fused", "PERSONAL_FACT_RANK": "5"}
    results, state, _ = _unified(on_off)
    assert "authority" not in state
    assert paths(results)[:5] == ["n0.md", "n1.md", "n2.md", "n3.md", "USER.md"]
    assert "docs/id.md" not in paths(results)
    assert not any("authority_prior" in r.get("fusion_debug", {}) for r in results)


def test_unified_search_pool_lift_and_doc_injection():
    secret = "Synthetic Secret Value"
    authority.set_sources_provider(
        lambda: [{"subject": "person:owner", "names": [secret], "documents": ["docs/id.md"]}]
    )
    env = {
        "NIMBLE_RERANK_STAGE": "fused",
        "PERSONAL_FACT_RANK": "5",
        "AUTHORITY_PRIOR": "1",
        "AUTHORITY_PRIOR_MAX": "2",
    }
    sent = {}

    def nimble(q, rows):
        sent["paths"] = paths(rows)
        return rows

    try:
        results, state, _ = _unified(env, nimble=nimble)
    finally:
        authority.set_sources_provider(server._fact_authority_sources)
    assert state["authority"] == {
        "paths": 4,
        "curated_paths": 0,
        "doc_paths": 1,
        "rank": 1,
        "max": 2,
    }
    assert secret.casefold() not in repr((results, state)).casefold()
    # Rerank window is 3 and at most half of it is pulled in: USER.md enters at its tail.
    assert sent["paths"][:3] == ["n0.md", "n1.md", "USER.md"]
    assert results[0]["fusion_debug"]["authority_pool_from"] == 5
    assert paths(results)[:3] == ["USER.md", "docs/id.md", "n0.md"]
    assert results[0]["fusion_debug"]["authority_prior"] == {"from_rank": 3, "to_rank": 1}
    assert results[1]["fusion_debug"]["authority_prior"] == {"from_rank": 8, "to_rank": 2}


def test_unified_search_lanes_stage_skips_pool():
    env = {"PERSONAL_FACT_RANK": "5", "AUTHORITY_PRIOR": "1"}
    results, state, _ = _unified(env)
    assert state["authority"]["max"] == 1
    assert results[0]["path"] == "USER.md"


def test_unified_search_without_rerank_config_skips_pool():
    env = {"NIMBLE_RERANK_STAGE": "fused", "PERSONAL_FACT_RANK": "5", "AUTHORITY_PRIOR": "1"}
    with patch.object(server, "nimble_settings", return_value=None):
        main = object()
        with (
            patch.dict(os.environ, {**CLEAN_ENV, "UNIFIED_FUSION_MODE": "rrf", **env}, clear=True),
            patch.object(server, "store", main),
            patch.object(server, "archive_store", None),
            patch.object(server, "documents_store", None),
            patch.object(server, "hybrid_search", return_value=[row("a.md"), row("USER.md")]),
            patch.object(server, "nimble_rerank", side_effect=lambda q, rows: rows),
        ):
            results = server.unified_search_with_coverage(
                "my birthday", 5, "main", "tool", debug=True
            )[0]
    assert paths(results)[0] == "USER.md"
    assert "authority_pool_from" not in results[0]["fusion_debug"]
