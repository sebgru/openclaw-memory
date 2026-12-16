"""Synthetic private-fact regressions; no owner data or private paths."""

import copy
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store import server
from memory_store.facts import (
    REGISTRY,
    FactError,
    FactStore,
    authorized,
    resolve,
    token_from_env,
    validate,
)

AT = datetime(2026, 11, 22, 12, tzinfo=UTC)
STAMP = "2026-11-22T12:00:00Z"
CONFIRM = {
    "by": "owner",
    "at": STAMP,
    "session_ref": "session:synthetic#yes1",
    "assurance": "agent_asserted",
}


def claim(n=1, source="document", value="Example Org", date="2026-11-01", **kw):
    fact = dict(
        fact_id=f"f_{n:08d}",
        subject="person:owner",
        predicate="employment.employer",
        item_key=None,
        value=value,
        value_type="string",
        unit=None,
        valid_from=None,
        valid_to=None,
        last_verified=None,
        recorded_at=STAMP,
        privacy_class="employment",
        confidence=0.6,
        status="candidate",
        source_class=source,
        provenance={
            "kind": {
                "owner_stated": "session",
                "conversation": "session",
                "document": "document",
                "mail": "mail",
            }[source],
            "ref": "mh_" + "a" * 64 if source == "mail" else "synthetic/source",
            "evidence_date": date,
        },
    )
    if source == "owner_stated":
        fact.update(
            status="current",
            confidence=0.95,
            confirmation=dict(CONFIRM, at="2026-09-01T12:00:00Z"),
            last_verified="2026-09-01",
        )
    fact.update(kw)
    validate("Fact", fact)
    return fact


def draft(**kw):
    result = dict(
        action="add",
        subject="person:owner",
        predicate="employment.employer",
        value="Example Org",
        value_type="string",
        unit=None,
        valid_from=None,
        privacy_class="employment",
        origin={"session_ref": "session:synthetic#proposal", "audience": "owner_private"},
    )
    result.update(kw)
    return result


@pytest.fixture
def store(tmp_path):
    return FactStore(tmp_path / "private.sqlite", enabled=True, clock=lambda: AT)


def confirmed(store, **kw):
    d = store.draft(draft(**kw))
    return store.confirm(d["draft_id"], CONFIRM)["facts"][0]


def lookup(rows, **kw):
    return resolve(rows, "person:owner", "employment.employer", as_of=STAMP, **kw)


def test_flag_off_and_unused_lane_create_nothing(tmp_path):
    path = tmp_path / "facts.sqlite"
    s = FactStore(path)
    for call in (
        lambda: s.draft(draft()),
        lambda: s.read("person:owner", "employment.employer"),
        lambda: s.confirm("d_12345678", CONFIRM),
        lambda: s.ingest_candidate(claim()),
    ):
        with pytest.raises(FactError):
            call()
    assert not path.exists()
    s.enabled = True
    assert s.read("person:owner", "employment.employer")["state"] == "not_found"
    s.draft(draft())
    assert not path.exists()


def test_capture_confirm_is_one_time_and_owner_stated(store):
    d = store.draft(draft())
    validate("CaptureDraft", d)
    assert d["expires_at"] == "2026-11-23T12:00:00Z"
    assert not Path(store.path).exists()
    result = store.confirm(d["draft_id"], CONFIRM)
    fact = result["facts"][0]
    assert fact["source_class"] == "owner_stated" and fact["status"] == "current"
    assert fact["confirmation"] == CONFIRM
    assert store.read("person:owner", "employment.employer")["current"] == fact
    with pytest.raises(FactError):
        store.confirm(d["draft_id"], CONFIRM)


@pytest.mark.parametrize(
    "confirmation",
    [
        {},
        dict(CONFIRM, by="extractor"),
        dict(CONFIRM, session_ref=""),
        dict(CONFIRM, session_ref="other-session#yes"),
        dict(CONFIRM, session_ref="session:synthetic#proposal"),
        dict(CONFIRM, session_ref="session:synthetic#"),
        dict(CONFIRM, at="2026-11-23T12:00:00Z"),
    ],
)
def test_ambiguous_confirmation_rejected(store, confirmation):
    d = store.draft(draft())
    with pytest.raises(FactError):
        store.confirm(d["draft_id"], confirmation)
    assert not Path(store.path).exists()


def test_expiry_exactly_24_hours(store):
    d = store.draft(draft())
    store.clock = lambda: AT + timedelta(hours=24)
    with pytest.raises(FactError, match="expired"):
        store.confirm(d["draft_id"], CONFIRM)
    assert not Path(store.path).exists()


@pytest.mark.parametrize(
    "value",
    [
        "password: synthetic",
        "api_key=synthetic",
        "sk-syntheticcredential123456789",
        {"note": "Bearer synthetic"},
        {"nested": {"excerpt": "forbidden"}},
        "https://user:synthetic@example.invalid",
    ],
)
def test_secret_screening_before_draft_storage(store, value):
    with pytest.raises(FactError):
        store.draft(draft(value=value))
    assert not store._drafts and not Path(store.path).exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"predicate": "credential.password"},
        {"predicate": "custom.note"},
        {"predicate": "person.age"},
        {"predicate": "health.glucose_now"},
        {"privacy_class": "shareable"},
        {"value_type": "quantity", "unit": "kg"},
        {"origin": {"session_ref": "s#message", "audience": "group"}},
        {"value": {"x": "string expected"}},
        {"will_supersede": []},
    ],
)
def test_schema_and_registry_fail_closed(store, changes):
    with pytest.raises(FactError):
        store.draft(draft(**changes))


def test_replace_symmetric_links_exclusive_end_and_read_only_history(store):
    old = confirmed(store, valid_from="2025-01-01")
    replacement = store.draft(
        draft(action="replace", value="Next Example Org", valid_from="2026-11-01")
    )
    assert replacement["will_supersede"] == [old["fact_id"]]
    new = store.confirm(replacement["draft_id"], CONFIRM)["facts"][0]
    assert new["supersedes"] == [old["fact_id"]]
    current = store.read("person:owner", "employment.employer", include_history=True)
    assert current["current"]["fact_id"] == new["fact_id"]
    historical = current["historical"][0]
    assert historical["status"] == "superseded" and historical["superseded_by"] == new["fact_id"]
    assert historical["valid_to"] == "2026-11-01"
    before = Path(store.path).read_bytes()
    assert (
        store.read("person:owner", "employment.employer", as_of="2026-10-31")["current"]["fact_id"]
        == old["fact_id"]
    )
    assert Path(store.path).read_bytes() == before
    with sqlite3.connect(store.path) as db:
        events = db.execute("SELECT * FROM lifecycle").fetchall()
        assert len(events) == 3
        assert "Example Org" not in str(events)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM lifecycle")


def test_replace_stale_draft_rolls_back(store):
    confirmed(store, valid_from="2025-01-01")
    a = store.draft(draft(action="replace", value="A", valid_from="2026-01-01"))
    b = store.draft(draft(action="replace", value="B", valid_from="2026-02-01"))
    store.confirm(a["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="changed"):
        store.confirm(b["draft_id"], CONFIRM)
    assert store.read("person:owner", "employment.employer")["current"]["value"] == "A"


def test_unknown_replacement_start_rejected(store):
    confirmed(store)
    with pytest.raises(FactError):
        store.draft(draft(action="replace"))


def test_set_end_leaves_other_member_and_historical_intervals(store):
    common = dict(
        predicate="family.child",
        value_type="entity_ref",
        privacy_class="family",
        valid_from="2020-01-01",
    )
    a = confirmed(store, **common, value="person:child_a", item_key="person:child_a")
    confirmed(store, **common, value="person:child_b", item_key="person:child_b")
    d = store.draft(
        draft(
            **common,
            value="person:child_a",
            item_key="person:child_a",
            action="end",
            target_fact_ids=[a["fact_id"]],
            valid_to="2026-01-01",
        )
    )
    store.confirm(d["draft_id"], CONFIRM)
    assert store.read("person:owner", "family.child", "person:child_a")["state"] == "not_found"
    assert store.read("person:owner", "family.child", "person:child_b")["state"] == "resolved"
    assert (
        store.read("person:owner", "family.child", "person:child_a", as_of="2025-01-01")["state"]
        == "resolved"
    )


def test_retract_purges_payload_and_retains_value_free_tombstone(store):
    fact = confirmed(store, value="SYNTHETIC_FORGET_MARKER")
    pending = store.draft(draft(value="SYNTHETIC_FORGET_MARKER"))
    d = store.draft(draft(action="retract", value=fact["value"], target_fact_ids=[fact["fact_id"]]))
    store.confirm(d["draft_id"], CONFIRM)
    assert store.read("person:owner", "employment.employer")["state"] == "not_found"
    assert b"SYNTHETIC_FORGET_MARKER" not in Path(store.path).read_bytes()
    assert pending["draft_id"] not in store._drafts
    with sqlite3.connect(store.path) as db:
        tombstone = json.loads(db.execute("SELECT payload FROM tombstones").fetchone()[0])
        validate("RetractionTombstone", tombstone)
        assert "value" not in tombstone


def test_ingest_cannot_promote_or_overwrite(store):
    f = claim()
    store.ingest_candidate(f)
    with pytest.raises(FactError):
        store.ingest_candidate(dict(f, value="changed"))
    with pytest.raises(FactError):
        store.ingest_candidate(claim(2, source="owner_stated"))
    assert store.read("person:owner", "employment.employer")["current"]["status"] == "candidate"


def test_owner_over_old_document_new_mail_and_new_credible_document():
    owner = claim(1, "owner_stated", "Org A")
    old = claim(2, value="Org B", date="2023-01-01")
    mail = claim(3, "mail", "Org B", date="2026-11-01")
    result = lookup([owner, old, mail])
    assert result["current"]["value"] == "Org A" and result["source_rank"] == 0
    assert result["state"] == "resolved" and "noncurrent_claim" in result["disclosures"]
    newer = claim(4, value="Org C", date="2026-11-15")
    result = lookup([owner, old, newer])
    assert result["current"]["value"] == "Org A" and result["state"] == "conflict"


def test_document_precedence_and_unknown_and_equal_date_conflicts():
    a = claim(1, value="Org A", date="2024-01-01")
    b = claim(2, value="Org B", date="2026-11-01")
    result = lookup([a, b])
    assert result["current"]["value"] == "Org B"
    assert "unreviewed" in result["disclosures"]
    for c in [
        claim(3, value="Org C", date="2026-11-01", confidence=0.4),
        claim(4, value="Org D", date=None),
    ]:
        result = lookup([a, b, c])
        assert result["state"] == "conflict" and "current" not in result


def test_recent_conversation_and_expiry_do_not_mutate():
    a = claim(1, value="Org A", date="2023-01-01")
    b = claim(2, "conversation", value="Org B", date="2026-10-05")
    before = copy.deepcopy([a, b])
    result = lookup([a, b])
    assert result["source_rank"] == 1 and result["current"]["value"] == "Org B"
    result = resolve([a, b], "person:owner", "employment.employer", as_of="2026-12-10")
    assert result["source_rank"] == 2 and result["current"]["value"] == "Org B"
    assert [a, b] == before


def test_seeded_owner_conflict_not_resolved_by_confidence():
    result = lookup(
        [claim(1, "owner_stated", "Org A"), claim(2, "owner_stated", "Org B", confidence=1)]
    )
    assert result["state"] == "conflict" and "current" not in result


def weight(n, date, value, source="conversation"):
    return claim(
        n,
        source,
        value,
        date,
        predicate="body.weight",
        value_type="quantity",
        unit="kg",
        privacy_class="health",
        valid_from=date,
    )


def test_series_latest_beats_old_owner_and_same_day_conflicts():
    rows = [weight(1, "2021-01-01", 80, "owner_stated"), weight(2, "2026-11-18", 90)]
    r = resolve(rows, "person:owner", "body.weight", as_of=STAMP, include_history=True)
    assert r["current"]["value"] == 90 and len(r["historical"]) == 1
    assert "supersedes" not in rows[1]
    rows.append(weight(3, "2026-11-18", 91))
    r = resolve(rows, "person:owner", "body.weight", as_of=STAMP)
    assert r["state"] == "conflict" and "current" not in r
    r = resolve(rows[:2], "person:owner", "body.weight", as_of="2026-12-20")
    assert r["state"] == "resolved_stale"


def test_static_dob_recency_does_not_choose_truth():
    rows = [
        claim(
            i,
            value=v,
            date=d,
            predicate="identity.date_of_birth",
            value_type="date",
            privacy_class="identity",
        )
        for i, v, d in [(1, "1980-01-01", "2020-01-01"), (2, "1981-01-01", "2026-01-01")]
    ]
    assert (
        resolve(rows, "person:owner", "identity.date_of_birth", as_of=STAMP)["state"] == "conflict"
    )


def test_low_confidence_mail_only_missing_and_unknown_disclosures():
    assert lookup([])["state"] == "not_found"
    assert lookup([claim(confidence=0.3)])["state"] == "unverified_only"
    r = lookup([claim(source="mail")])
    assert r["state"] == "unverified_only" and "mail_only" in r["disclosures"]
    r = lookup([claim(date=None)])
    assert {"unknown_source_date", "uncertain_validity", "unreviewed"} <= set(r["disclosures"])


def test_token_env_file_and_constant_time_comparison(tmp_path):
    path = tmp_path / "token"
    path.write_text("synthetic-only\n")
    assert token_from_env({"MEMORY_FACTS_WRITE_TOKEN_FILE": str(path)}) == "synthetic-only"
    assert token_from_env({"MEMORY_FACTS_WRITE_TOKEN_FILE": str(path / "missing")}) == ""
    assert authorized("Bearer synthetic-only", "synthetic-only")
    assert not authorized("Bearer wrong", "synthetic-only")
    assert not authorized(None, "")


@pytest.fixture
def api(store):
    with (
        patch.object(server, "FACTS_ENABLED", True),
        patch.object(server, "FACTS_TOKEN", "synthetic-only"),
        patch.object(server, "fact_store", store),
    ):
        http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def request(method, path, payload=None, token="synthetic-only"):
            c = HTTPConnection(*http.server_address)
            headers = {"Authorization": "Bearer " + token} if token is not None else {}
            c.request(method, path, json.dumps(payload) if payload is not None else None, headers)
            r = c.getresponse()
            result = r.status, json.loads(r.read())
            c.close()
            return result

        request.address = http.server_address
        yield request
        http.shutdown()
        http.server_close()
        thread.join()


@pytest.mark.parametrize(
    "path,method",
    [
        ("/facts/current?subject=person:owner&predicate=employment.employer", "GET"),
        ("/facts/drafts", "POST"),
        ("/facts/confirm", "POST"),
        ("/facts/end", "POST"),
        ("/facts/retract", "POST"),
        (
            "/unified/search?q=example&fact_subject=person:owner&fact_predicate=employment.employer",
            "GET",
        ),
    ],
)
def test_api_missing_wrong_right_token_and_fail_closed(api, path, method):
    assert api(method, path, draft(), token=None)[0] == 401
    assert api(method, path, draft(), token="wrong")[0] == 401
    assert api(method, path, draft())[0] not in {401, 503}
    with patch.object(server, "FACTS_TOKEN", ""):
        assert api(method, path, draft())[0] == 503


def test_api_capture_and_unified_block_ahead_of_evidence(api):
    status, d = api("POST", "/facts/drafts", draft())
    assert status == 200
    assert (
        api("POST", "/facts/confirm", {"draft_id": d["draft_id"], "confirmation": CONFIRM})[0]
        == 200
    )
    with patch.object(server, "unified_search_with_coverage", return_value=([], [], {}, {})):
        status, payload = api(
            "GET",
            "/unified/search?q=example&fact_subject=person:owner&fact_predicate=employment.employer",
        )
    assert status == 200 and list(payload)[0] == "current_state"
    assert payload["current_state"][0]["current"]["value"] == "Example Org"


def test_flag_off_api_surface_unchanged(api, store):
    with patch.object(server, "FACTS_ENABLED", False):
        for path in ["/facts/drafts", "/facts/confirm", "/facts/end", "/facts/retract"]:
            assert api("POST", path, draft())[0] == 404
        assert api("GET", "/facts/current")[0] == 404
        with patch.object(server, "unified_search_with_coverage", return_value=([], [], {}, {})):
            status, data = api(
                "GET",
                "/unified/search?q=example&fact_subject=person:owner&fact_predicate=employment.employer",
                token=None,
            )
            assert status == 200 and data == {
                "results": [],
                "coverage": {},
                "fusion": "legacy",
            }
    assert not Path(store.path).exists()


def test_private_fact_access_logs_are_redacted(api, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="memory_store"):
        api(
            "GET",
            "/facts/current?subject=person:owner&predicate=employment.employer&as_of=PRIVATE_MARKER",
        )
    assert "PRIVATE_MARKER" not in caplog.text


def test_schema_scrubbed_generic_only():
    from memory_store.facts import _SCHEMA

    text = json.dumps(_SCHEMA)
    assert "excerpt" not in text
    for private in ("/private/workspace", "PRIVATE_OWNER_SENTINEL", "migration"):
        assert private not in text
    assert "pref.timezone" in REGISTRY


def test_derived_age_calendar_boundaries_leap_day_and_privacy():
    dob = claim(
        1,
        "owner_stated",
        "2020-02-29",
        predicate="identity.date_of_birth",
        value_type="date",
        subject="person:child_a",
        privacy_class="family",
    )
    for date, expected in [("2026-02-28", 5), ("2026-03-01", 6)]:
        r = resolve([dob], "person:child_a", "person.age", as_of=date)
        assert r["derived_value"] == expected and r["derived_privacy_class"] == "family"
        assert r["derived_from"] == [dob["fact_id"]] and "derived" in r["disclosures"]
    other = dict(dob, fact_id="f_00000002", value="2021-02-28")
    r = resolve([dob, other], "person:child_a", "person.age", as_of=STAMP)
    assert r["state"] == "conflict" and "derived_value" not in r
    assert resolve([], "person:child_a", "person.age", as_of=STAMP)["state"] == "not_found"


def test_derived_age_owner_timezone():
    dob = claim(
        1,
        "owner_stated",
        "2000-11-23",
        predicate="identity.date_of_birth",
        value_type="date",
        privacy_class="identity",
    )
    r = resolve(
        [dob], "person:owner", "person.age", as_of="2026-11-22T23:30:00Z", timezone="Europe/Berlin"
    )
    assert r["derived_value"] == 26


def test_capture_conflicting_owner_claims_and_retraction_reconcile(store):
    first = confirmed(store)
    second = confirmed(store, value="Another Synthetic Org")
    assert second["status"] == "conflict" and first["fact_id"] in second["conflicts_with"]
    r = store.read("person:owner", "employment.employer")
    assert r["state"] == "conflict" and "current" not in r
    d = store.draft(
        draft(action="retract", value=second["value"], target_fact_ids=[second["fact_id"]])
    )
    store.confirm(d["draft_id"], CONFIRM)
    assert store.read("person:owner", "employment.employer")["current"]["status"] == "current"


def test_forget_historical_fact_and_suppress_reextraction(store):
    candidate = claim()
    store.ingest_candidate(candidate)
    d = store.draft(draft(action="retract", target_fact_ids=[candidate["fact_id"]]))
    store.confirm(d["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="suppressed"):
        store.ingest_candidate(dict(candidate, fact_id="f_00000002"))
    old = confirmed(store, valid_from="2025-01-01")
    d = store.draft(draft(action="replace", value="New Synthetic Org", valid_from="2026-01-01"))
    store.confirm(d["draft_id"], CONFIRM)
    d = store.draft(draft(action="retract", value=old["value"], target_fact_ids=[old["fact_id"]]))
    store.confirm(d["draft_id"], CONFIRM)
    r = store.read("person:owner", "employment.employer", include_history=True)
    assert not r.get("historical")


def test_retract_readback_cannot_target_other_value(store):
    old = confirmed(store)
    with pytest.raises(FactError, match="read-back"):
        store.draft(
            draft(action="retract", value="Not the target value", target_fact_ids=[old["fact_id"]])
        )


def test_two_vehicle_keys_no_sale_inferred_and_staleness():
    rows = [
        claim(
            i,
            value={"vehicle": key},
            date=date,
            predicate="vehicle.owned",
            value_type="structured",
            item_key=key,
            privacy_class="financial",
            last_verified=date,
        )
        for i, key, date in [(1, "car_a", "2019-01-01"), (2, "car_b", "2026-01-01")]
    ]
    a = resolve(rows, "person:owner", "vehicle.owned", "car_a", STAMP)
    b = resolve(rows, "person:owner", "vehicle.owned", "car_b", STAMP)
    assert a["state"] == "resolved_stale" and b["state"] == "resolved"
    assert a["current"]["valid_to"] is None and b["current"]["valid_to"] is None


def test_api_backend_unavailable_is_not_not_found(api, store):
    with patch.object(store, "read", side_effect=sqlite3.OperationalError("synthetic")):
        status, body = api(
            "GET", "/facts/current?subject=person:owner&predicate=employment.employer"
        )
        assert status == 503 and body["state"] == "unavailable"
        validate("ResolvedFact", body)
        with patch.object(server, "unified_search_with_coverage", return_value=([], [], {}, {})):
            status, body = api(
                "GET",
                "/unified/search?q=example&fact_subject=person:owner&fact_predicate=employment.employer",
            )
            assert status == 200 and body["current_state"][0]["state"] == "unavailable"


def test_startup_flag_off_and_missing_token_no_db_creation(tmp_path):
    import os
    import subprocess

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        "SQLITE_PATH": str(tmp_path / "index.db"),
        "DOCUMENTS_ROOT": "",
        "ARCHIVE_ROOT": "",
        "MEMORY_FACTS_SQLITE_PATH": str(tmp_path / "facts.db"),
        "MEMORY_FACTS_WRITE_TOKEN": "",
        "MEMORY_FACTS_WRITE_TOKEN_FILE": "",
        "QDRANT_URL": "",
    }
    for enabled in ("false", "true"):
        result = subprocess.run(
            [sys.executable, "-c", "from memory_store import server; print(server.FACTS_ENABLED)"],
            env={**env, "MEMORY_FACTS_ENABLED": enabled},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert not (tmp_path / "facts.db").exists()
        assert ("fail closed" in result.stderr) == (enabled == "true")


@pytest.mark.parametrize(
    "changes",
    [
        {
            "predicate": "family.child",
            "value": "person:child_a",
            "value_type": "entity_ref",
            "privacy_class": "family",
        },
        {"item_key": "unexpected"},
        {
            "predicate": "body.weight",
            "value": 80,
            "value_type": "quantity",
            "unit": "kg",
            "privacy_class": "health",
        },
        {"valid_from": "2026-01-02", "valid_to": "2026-01-01"},
        {"origin": {"session_ref": "missing-message", "audience": "owner_private"}},
        {"target_fact_ids": ["f_00000001"]},
    ],
)
def test_capture_semantic_failure_matrix(store, changes):
    with pytest.raises(FactError):
        store.draft(draft(**changes))


def test_invalid_draft_type_and_pending_limit(store):
    with pytest.raises(FactError):
        store.draft([])
    for i in range(100):
        store.draft(draft(value=f"Synthetic {i}"))
    with pytest.raises(FactError, match="limit"):
        store.draft(draft())
    store.clock = lambda: AT + timedelta(days=1)
    assert store.draft(draft())["draft_id"]
    assert len(store._drafts) == 1


def test_unknown_targets_and_no_existing_replace(store):
    with pytest.raises(FactError, match="no target"):
        store.draft(draft(action="replace", valid_from="2026-01-01"))
    old = confirmed(store, valid_from="2020-01-01")
    with pytest.raises(FactError, match="existing"):
        store.draft(
            draft(
                action="replace",
                predicate="pref.language",
                privacy_class="shareable",
                valid_from="2026-01-01",
            )
        )
    with pytest.raises(FactError, match="target"):
        store.draft(draft(action="retract", target_fact_ids=["f_99999999"]))
    with pytest.raises(FactError, match="transition"):
        store.draft(draft(action="replace", valid_from="2019-01-01"))
    with pytest.raises(FactError, match="duplicate"):
        confirmed(store, valid_from="2020-01-01")
    assert store.read("person:owner", "employment.employer")["current"]["fact_id"] == old["fact_id"]


def test_series_capture_preserves_observations_and_refuses_end(store):
    common = dict(predicate="body.weight", value_type="quantity", unit="kg", privacy_class="health")
    a = confirmed(store, **common, value=80, valid_from="2020-01-01")
    confirmed(store, **common, value=90, valid_from="2026-11-20")
    with pytest.raises(FactError, match="state/set"):
        store.draft(
            draft(
                **common,
                value=80,
                valid_from="2020-01-01",
                action="end",
                target_fact_ids=[a["fact_id"]],
                valid_to="2026-01-01",
            )
        )
    result = store.read("person:owner", "body.weight", include_history=True)
    assert result["current"]["value"] == 90 and len(result["historical"]) == 1


def test_candidate_then_owner_add_and_changed_replacement_target_set(store):
    store.ingest_candidate(claim())
    first = confirmed(store)
    replacement = store.draft(draft(action="replace", value="Replacement", valid_from="2026-01-01"))
    confirmed(store, value="Additional conflict")
    with pytest.raises(FactError, match="replacement changed"):
        store.confirm(replacement["draft_id"], CONFIRM)
    assert store.read("person:owner", "employment.employer")["state"] == "conflict"
    assert first["status"] == "current"


def test_bad_query_type_and_unknown_predicate():
    from memory_store.facts import instant

    with pytest.raises(FactError):
        instant(1)
    with pytest.raises(FactError):
        resolve([], "person:owner", "custom.unknown")
    r = resolve(
        [claim(), claim(2, "mail", "Older org", date="2020-01-01")],
        "person:owner",
        "employment.employer",
    )
    assert r["current"]["value"] == "Example Org"


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/facts/drafts", []),
        ("/facts/drafts", "x" * 17000),
        ("/facts/confirm", {"draft_id": [], "confirmation": CONFIRM}),
        ("/facts/confirm", {}),
        ("/facts/end", draft(action="add")),
        ("/facts/retract", draft(action="add")),
    ],
)
def test_api_malformed_requests_are_generic(api, path, payload):
    status, result = api("POST", path, payload)
    assert status == 400 and "error" in result


def test_api_empty_missing_params_and_write_unavailable(api, store):
    assert api("POST", "/facts/drafts")[0] == 400
    assert api("GET", "/facts/current")[0] == 400
    assert api("GET", "/unified/search?q=x&fact_subject=person:owner")[0] == 400
    with patch.object(store, "draft", side_effect=sqlite3.OperationalError("PRIVATE_MARKER")):
        status, result = api("POST", "/facts/drafts", draft())
        assert status == 503 and "PRIVATE_MARKER" not in str(result)


def test_token_inline_and_wrong_scheme():
    assert token_from_env({"MEMORY_FACTS_WRITE_TOKEN": " synthetic-only "}) == "synthetic-only"
    assert not authorized("Basic synthetic-only", "synthetic-only")


def test_same_index_and_fact_path_refused_at_startup(tmp_path):
    import os
    import subprocess

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        "SQLITE_PATH": str(tmp_path / "same.db"),
        "DOCUMENTS_ROOT": "",
        "ARCHIVE_ROOT": "",
        "MEMORY_FACTS_SQLITE_PATH": str(tmp_path / "same.db"),
        "MEMORY_FACTS_ENABLED": "true",
        "QDRANT_URL": "",
    }
    result = subprocess.run(
        [sys.executable, "-c", "from memory_store import server"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "must be separate" in result.stderr


def test_replacement_never_closes_weaker_claim_intervals(store):
    candidate = claim(1, value="Document-only older org")
    store.ingest_candidate(candidate)
    owner = confirmed(store, valid_from="2025-01-01")
    d = store.draft(draft(action="replace", value="Next Org", valid_from="2026-01-01"))
    assert d["will_supersede"] == [owner["fact_id"]]
    store.confirm(d["draft_id"], CONFIRM)
    with sqlite3.connect(store.path) as db:
        weaker = json.loads(
            db.execute(
                "SELECT payload FROM facts WHERE fact_id=?", (candidate["fact_id"],)
            ).fetchone()[0]
        )
    assert weaker["status"] == "candidate" and weaker["valid_to"] is None
    assert "superseded_by" not in weaker


def test_internal_lifecycle_cannot_mutate_claim_value(store):
    fact = confirmed(store)
    with pytest.raises(FactError, match="immutable"), store._db() as db:
        store._save(db, dict(fact, value="Illegitimate mutation"), "end", "current")
    assert store.read("person:owner", "employment.employer")["current"]["value"] == fact["value"]


@pytest.mark.parametrize(
    "value",
    [
        "garbage",
        "2020-13-45",
        "2020-01-01T25:00:00Z",
        "20200101",
        "2020-W01-1",
        "2020-01-01T12:00:00",
        "2020-01-01T12:00Z",
    ],
)
@pytest.mark.parametrize("field", ["valid_from", "valid_to"])
def test_review_m1_bad_date_rejected_before_draft_retention(store, value, field):
    with pytest.raises(FactError):
        store.draft(draft(**{field: value}))
    assert not store._drafts and not Path(store.path).exists()
    assert store.read("person:owner", "employment.employer")["state"] == "not_found"


@pytest.mark.parametrize("field", ["recorded_at", "last_verified", "provenance", "evidence"])
def test_review_m1_bad_ingest_dates_rejected(store, field):
    fact = claim()
    if field == "provenance":
        fact["provenance"]["evidence_date"] = "not-a-date"
    elif field == "evidence":
        fact["evidence"] = [{**fact["provenance"], "evidence_date": "not-a-date"}]
    else:
        fact[field] = "not-a-date"
    with pytest.raises(FactError):
        store.ingest_candidate(fact)
    assert not Path(store.path).exists()


def test_review_m1_valid_formats_and_confirmation_rejection(store):
    from memory_store.facts import instant

    for date in ["2020-01-01", "2020-01-01T12:34:56Z", "2020-01-01T12:34:56.123+02:00"]:
        assert instant(date)
        assert store.draft(draft(valid_from=date))["valid_from"] == date
    with pytest.raises(FactError):
        instant("2020-13-45")
    with pytest.raises(FactError):
        store.confirm(next(iter(store._drafts)), dict(CONFIRM, at="not-a-date"))
    assert not Path(store.path).exists()


@pytest.mark.parametrize("source", ["document", "conversation"])
def test_review_m2_weak_newer_evidence_cannot_flip_document_choice(source):
    a = claim(1, value="Org A", date="2024-01-01")
    b = claim(2, value="Org B", date="2024-06-01")
    weak = claim(3, source, value="Org Z", date="2026-11-01", confidence=0.3)
    result = lookup([a, b, weak])
    assert result["state"] == "resolved"
    assert result["current"]["fact_id"] == b["fact_id"]
    assert result["source_rank"] == 2 and result["source_tier"] == "document_newer"
    assert weak in result["alternatives"]


def raw_request(address, payload):
    import socket

    with socket.create_connection(address, timeout=3) as connection:
        connection.sendall(payload)
        data = bytearray()
        while chunk := connection.recv(65536):
            data.extend(chunk)
    return bytes(data)


@pytest.mark.parametrize("line", [b"GET / HTTP/9.9\r\n\r\n", b"garbage request line\r\n\r\n"])
def test_review_m1_minor_malformed_request_line_has_no_traceback(api, capfd, line):
    response = raw_request(api.address, line)
    assert b"Error response" in response
    assert b"Traceback" not in response
    assert "AttributeError" not in capfd.readouterr().err


def test_review_n1_deep_json_is_a_generic_400_not_connection_crash(api, capfd):
    body = b"[" * 1500 + b"0" + b"]" * 1500
    response = raw_request(
        api.address,
        b"POST /facts/drafts HTTP/1.0\r\nAuthorization: Bearer synthetic-only\r\nContent-Length: "
        + str(len(body)).encode()
        + b"\r\n\r\n"
        + body,
    )
    assert b"400 Bad Request" in response and b"invalid or expired fact capture" in response
    assert "RecursionError" not in capfd.readouterr().err


def test_review_m2_minor_assurance_is_persisted_and_returned(api, store):
    d = store.draft(draft())
    confirmation = {k: v for k, v in CONFIRM.items() if k != "assurance"}
    fact = store.confirm(d["draft_id"], confirmation)["facts"][0]
    assert fact["confirmation"]["assurance"] == "agent_asserted"
    status, current = api(
        "GET", "/facts/current?subject=person:owner&predicate=employment.employer"
    )
    assert status == 200
    assert current["source_tier"] == "T0_owner_asserted"
    assert current["current"]["confirmation"]["assurance"] == "agent_asserted"
    with sqlite3.connect(store.path) as db:
        saved = json.loads(db.execute("SELECT payload FROM facts").fetchone()[0])
    assert saved["confirmation"]["assurance"] == "agent_asserted"
    validate("Fact", saved)
    saved["confirmation"].pop("assurance")
    with pytest.raises(FactError):
        validate("Fact", saved)


def test_review_m3_disabled_import_does_not_load_jsonschema(tmp_path):
    import os
    import subprocess

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        "SQLITE_PATH": str(tmp_path / "index.db"),
        "DOCUMENTS_ROOT": "",
        "ARCHIVE_ROOT": "",
        "MEMORY_FACTS_ENABLED": "false",
        "QDRANT_URL": "",
    }
    script = """
import builtins, sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.startswith(('jsonschema', 'rfc3339_validator')):
        raise ImportError('optional dependency deliberately unavailable')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from memory_store import server
assert not server.FACTS_ENABLED
assert not any(name.startswith('jsonschema') for name in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "value",
    [
        "passphrase synthetic",
        "secret synthetic",
        "token synthetic",
        "PIN 4711",
        "CVV 123",
        "Kennwort synthetic",
        "Zugangsdaten synthetic",
        "otp seed synthetic",
        "p\u200ba\u200bssword synthetic",
        "ｐａｓｓｗｏｒｄ synthetic",
        "ｔｏｋｅｎ synthetic",
        "a" * 40,
        "b" * 64,
        "sk-abc",
        "JBSWY3DPEHPK3PXP",
        "Authorization: Basic Zm9vOmJhcg==",
    ],
)
def test_review_m4_secret_gaps_are_screened_before_retention(store, value):
    with pytest.raises(FactError, match="credential-like"):
        store.draft(draft(value=value))
    assert not store._drafts and not Path(store.path).exists()


@pytest.mark.parametrize("operation", ["read", "confirm", "invalid_confirm"])
def test_review_m5_all_expired_drafts_pruned_on_read_or_confirm(store, operation):
    first = store.draft(draft(value="Pending value A"))
    second = store.draft(draft(value="Pending value B"))
    store.clock = lambda: AT + timedelta(hours=24)
    if operation == "read":
        store.read("person:owner", "employment.employer")
    else:
        with pytest.raises(FactError):
            store.confirm(first["draft_id"], {} if operation == "invalid_confirm" else CONFIRM)
    assert first["draft_id"] not in store._drafts
    assert second["draft_id"] not in store._drafts
    assert not Path(store.path).exists()


def test_review_m6_concurrent_same_draft_commits_once(store):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    d = store.draft(draft())
    barrier = Barrier(2)

    def confirm():
        barrier.wait(timeout=3)
        try:
            return store.confirm(d["draft_id"], CONFIRM)
        except FactError:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: confirm(), range(2)))
    assert sum(result is not None for result in results) == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM facts").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM lifecycle").fetchone()[0] == 1


def test_review_m6_concurrent_conflicting_drafts_are_atomic_conflict(store):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    drafts = [store.draft(draft(value=value)) for value in ["Org A", "Org B"]]
    barrier = Barrier(2)

    def confirm(d):
        barrier.wait(timeout=3)
        return store.confirm(d["draft_id"], CONFIRM)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(confirm, drafts))
    assert len(results) == 2
    result = store.read("person:owner", "employment.employer")
    assert result["state"] == "conflict" and "current" not in result
    with sqlite3.connect(store.path) as db:
        records = [json.loads(row[0]) for row in db.execute("SELECT payload FROM facts")]
    assert len(records) == 2 and all(f["status"] == "conflict" for f in records)
    assert all(
        f["conflicts_with"] == [other["fact_id"] for other in records if other != f]
        for f in records
    )


def test_review_n3_default_absolute_and_relative_path_refused(tmp_path):
    import os
    import subprocess

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        "SQLITE_PATH": str(tmp_path / "index.db"),
        "DOCUMENTS_ROOT": "",
        "ARCHIVE_ROOT": "",
        "MEMORY_FACTS_ENABLED": "false",
        "QDRANT_URL": "",
    }
    env.pop("MEMORY_FACTS_SQLITE_PATH", None)
    result = subprocess.run(
        [sys.executable, "-c", "from memory_store import server; print(server.FACTS_PATH)"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip() == "/data/facts.db"
    result = subprocess.run(
        [sys.executable, "-c", "from memory_store import server"],
        env={**env, "MEMORY_FACTS_ENABLED": "true", "MEMORY_FACTS_SQLITE_PATH": "relative.db"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "must be absolute" in result.stderr
    assert not (tmp_path / "facts.db").exists()


def test_review_n6_schema_ddl_is_one_shot_for_existing_file(store):
    traces = []
    original = sqlite3.connect

    def connect(*args, **kwargs):
        db = original(*args, **kwargs)
        db.set_trace_callback(traces.append)
        return db

    with patch("memory_store.facts.sqlite3.connect", side_effect=connect):
        store.ingest_candidate(claim(1))
        store.ingest_candidate(claim(2))
    assert sum("CREATE TABLE IF NOT EXISTS facts" in sql for sql in traces) == 1
    assert store.read("person:owner", "employment.employer")["state"] == "resolved"


@pytest.mark.parametrize("token", ["synthetic-only", None, "wrong"])
@pytest.mark.parametrize(
    "keys",
    [
        "%66act_subject=person:owner&%66act_predicate=employment.employer",
        "fact_subject=person:owner&%66act_predicate=employment.employer",
        "%66act_subject=person:owner&fact_predicate=employment.employer",
    ],
)
def test_review2_f1_encoded_private_keys_never_enter_any_logs(api, caplog, token, keys):
    import logging

    path = (
        "/unified/search?q=PRIVATE_LOG_MARKER&"
        + keys
        + "&%66act_item_key=PRIVATE_ITEM_MARKER&%66act_as_of=PRIVATE_DATE_MARKER"
    )
    with caplog.at_level(logging.INFO, logger="memory_store"):
        assert api("GET", path, token=token)[0] == (400 if token == "synthetic-only" else 401)
    assert "path=/unified/search" in caplog.text
    for value in [
        "PRIVATE_LOG_MARKER",
        "PRIVATE_ITEM_MARKER",
        "PRIVATE_DATE_MARKER",
        "person:owner",
        "employment.employer",
        "%66act_",
        "?q=",
    ]:
        assert value not in caplog.text


def test_review2_f1_encoded_keys_success_masks_both_search_and_access_logs(api, caplog):
    import logging

    path = (
        "/unified/search?q=PRIVATE_LOG_MARKER&%66act_subject=person:owner"
        "&%66act_predicate=employment.employer&%66act_item_key=PRIVATE_ITEM_MARKER"
        "&%66act_as_of=2026-11-22"
    )
    with (
        caplog.at_level(logging.INFO, logger="memory_store"),
        patch.object(server, "unified_search_with_coverage", return_value=([], [], {}, {})),
    ):
        status, body = api("GET", path)
    assert status == 200 and "current_state" in body
    assert "private fact request path=/unified/search" in caplog.text
    for value in [
        "PRIVATE_LOG_MARKER",
        "PRIVATE_ITEM_MARKER",
        "2026-11-22",
        "person:owner",
        "%66act_",
    ]:
        assert value not in caplog.text


@pytest.mark.parametrize(
    "path",
    [
        "/facts/current?subject=PRIVATE_SUBJECT&predicate=PRIVATE_PREDICATE&q=PRIVATE_LOG_MARKER",
        "/facts/unknown?extra=PRIVATE_LOG_MARKER",
        "/%66acts/current?subject=PRIVATE_SUBJECT&q=PRIVATE_LOG_MARKER",
    ],
)
def test_review2_f1_fact_routes_log_only_normalized_safe_path(api, caplog, path):
    import logging

    with caplog.at_level(logging.INFO, logger="memory_store"):
        api("GET", path, token=None)
    assert "private fact request path=/facts/" in caplog.text
    assert "PRIVATE_" not in caplog.text and "?" not in caplog.text


def test_review2_f1_classifier_handles_blank_keys_and_malformed_targets():
    assert server.private_fact_log_path("/unified/search?%66act_subject=") == "/unified/search"
    assert server.private_fact_log_path("/unified/search?FACT_ITEM_KEY=value") == "/unified/search"
    assert server.private_fact_log_path("/facts/../facts/current?q=private") == "/facts/current"
    assert server.private_fact_log_path("//[bad") == "/"
    assert server.private_fact_log_path("/search?q=ordinary") is None


@pytest.mark.parametrize("token", ["synthetic-only", None, "wrong"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize(
    "path",
    [
        "/facts/../private?q=DOT_PRIVATE_MARKER",
        "/facts/%2e%2e/private?q=ENC_DOT_PRIVATE_MARKER",
        "/facts/current/../../private?subject=SUBJECT_MARKER",
        "/%66acts/%2e%2e/private?q=ENC_PREFIX_PRIVATE_MARKER",
    ],
)
def test_review3_private_dot_segment_404_logs(api, caplog, token, enabled, method, path):
    import logging

    assert server.private_fact_log_path(path) == "/facts/"
    with (
        caplog.at_level(logging.INFO, logger="memory_store"),
        patch.object(server, "FACTS_ENABLED", enabled),
    ):
        assert api(method, path, token=token)[0] == 404
    assert "private fact request path=/facts/" in caplog.text
    assert "MARKER" not in caplog.text and "?" not in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    ("path", "status"),
    [("/unknown?q=UNKNOWN_MARKER", 404), ("/search?limit=ERROR_MARKER", 400)],
)
def test_review3_nonprivate_error_access_logs_omit_query(api, caplog, enabled, path, status):
    import logging

    with (
        caplog.at_level(logging.INFO, logger="memory_store"),
        patch.object(server, "FACTS_ENABLED", enabled),
    ):
        assert api("GET", path)[0] == status
    assert caplog.records
    assert "MARKER" not in caplog.text and "?" not in caplog.text


def test_review2_f2_confirmation_ref_secret_rejected_before_file_or_write(store):
    d = store.draft(draft())
    bad = dict(CONFIRM, session_ref="session:synthetic#password:FAKE_ONLY")
    with pytest.raises(FactError, match="credential-like"):
        store.confirm(d["draft_id"], bad)
    assert not Path(store.path).exists()
    # Invalid metadata does not consume the legitimate unexpired draft.
    store.confirm(d["draft_id"], CONFIRM)
    before = Path(store.path).read_bytes()
    next_draft = store.draft(draft(value="Next synthetic org"))
    with pytest.raises(FactError, match="credential-like"):
        store.confirm(next_draft["draft_id"], bad)
    assert Path(store.path).read_bytes() == before
    assert b"FAKE_ONLY" not in before


@pytest.mark.parametrize(
    "field",
    [
        "notes",
        "item_key",
        "main_ref",
        "main_locator",
        "main_extractor",
        "evidence_ref",
        "evidence_locator",
        "evidence_extractor",
        "nested_value",
    ],
)
def test_review2_f2_all_retained_ingestion_text_screened_before_file(store, field):
    fact = claim()
    marker = "password:FAKE_INGEST_ONLY"
    if field in {"notes", "item_key"}:
        fact[field] = marker
        if field == "item_key":
            fact.update(
                predicate="vehicle.owned",
                value_type="structured",
                value={"vehicle": "example"},
                privacy_class="financial",
            )
    elif field == "nested_value":
        fact.update(
            predicate="vehicle.owned",
            value_type="structured",
            value={"nested": {"text": marker}},
            item_key="car_a",
            privacy_class="financial",
        )
    else:
        location, key = field.split("_", 1)
        provenance = {**fact["provenance"]}
        provenance[{"ref": "ref", "locator": "locator", "extractor": "extractor"}[key]] = marker
        if location == "main":
            fact["provenance"] = provenance
        else:
            fact["evidence"] = [provenance]
    with pytest.raises(FactError, match="credential-like"):
        store.ingest_candidate(fact)
    assert not Path(store.path).exists()


def test_review2_f2_only_schema_digest_locations_are_exempt(store):
    fact = claim()
    fact["provenance"]["content_sha256"] = "a" * 64
    fact["evidence"] = [
        {**fact["provenance"], "ref": "synthetic/evidence", "content_sha256": "b" * 64}
    ]
    store.ingest_candidate(fact)
    assert store.read("person:owner", "employment.employer")["current"] == fact
    before = Path(store.path).read_bytes()
    disguised = claim(
        2,
        predicate="vehicle.owned",
        value_type="structured",
        value={"content_sha256": "c" * 64},
        item_key="car_a",
        privacy_class="financial",
    )
    with pytest.raises(FactError, match="credential-like"):
        store.ingest_candidate(disguised)
    assert Path(store.path).read_bytes() == before
    invalid_digest = claim(3)
    invalid_digest["provenance"]["content_sha256"] = "password:FAKE_ONLY"
    with pytest.raises(FactError):
        store.ingest_candidate(invalid_digest)
    assert Path(store.path).read_bytes() == before


def test_review2_f3_tombstoned_id_cannot_be_reused_and_fresh_id_can_be_forgotten(store):
    first = claim(1, value="First synthetic value")
    store.ingest_candidate(first)
    d = store.draft(
        draft(action="retract", value=first["value"], target_fact_ids=[first["fact_id"]])
    )
    store.confirm(d["draft_id"], CONFIRM)
    before = Path(store.path).read_bytes()
    reused = dict(
        first,
        value="SECOND_PRIVATE_MARKER",
        provenance={**first["provenance"], "ref": "synthetic/different-source"},
    )
    with pytest.raises(FactError, match="permanently reserved"):
        store.ingest_candidate(reused)
    assert Path(store.path).read_bytes() == before
    assert store.read("person:owner", "employment.employer")["state"] == "not_found"
    fresh = dict(reused, fact_id="f_00000002")
    store.ingest_candidate(fresh)
    d = store.draft(
        draft(action="retract", value=fresh["value"], target_fact_ids=[fresh["fact_id"]])
    )
    store.confirm(d["draft_id"], CONFIRM)
    assert store.read("person:owner", "employment.employer")["state"] == "not_found"
    assert b"SECOND_PRIVATE_MARKER" not in Path(store.path).read_bytes()
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM tombstones").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM facts").fetchone()[0] == 0


def test_review2_f3_lifecycle_alone_reserves_ids_and_internal_save_fails_closed(store):
    fact = claim()
    with store._db() as db:
        store._audit(db, fact["fact_id"], "retract", "candidate", "retracted")
    with pytest.raises(FactError, match="permanently reserved"):
        store.ingest_candidate(fact)
    with pytest.raises(FactError, match="permanently reserved"), store._db() as db:
        store._save(db, fact, "ingest")
    assert store.read("person:owner", "employment.employer")["state"] == "not_found"


def test_review2_f1_fact_marked_legacy_unified_query_also_redacts_application_log(api, caplog):
    import logging

    with (
        caplog.at_level(logging.INFO, logger="memory_store"),
        patch.object(server, "unified_search_with_coverage", return_value=([], [], {}, {})),
    ):
        status, body = api(
            "GET", "/unified/search?q=PRIVATE_LOG_MARKER&%66act_item_key=PRIVATE_ITEM_MARKER"
        )
    assert status == 200 and "current_state" not in body
    assert "private fact request path=/unified/search" in caplog.text
    assert "PRIVATE_" not in caplog.text


def test_review2_f1_malformed_protocol_cannot_echo_private_raw_requestline(api, caplog):
    import logging

    line = (
        b"GET /unified/search?q=PRIVATE_LOG_MARKER&%66act_subject=PRIVATE_SUBJECT HTTP/9.9\r\n\r\n"
    )
    with caplog.at_level(logging.INFO, logger="memory_store"):
        response = raw_request(api.address, line)
    assert b"Error response" in response
    assert "request rejected before route parsing" in caplog.text
    assert "PRIVATE_" not in caplog.text and "%66act_" not in caplog.text


def test_derived_age_conflict_after_owner_current_skips_derived_value():
    dob = claim(
        1,
        "owner_stated",
        "1990-01-01",
        predicate="identity.date_of_birth",
        value_type="date",
        privacy_class="identity",
    )
    newer = claim(
        2,
        "document",
        "1991-01-01",
        date="2026-11-01",
        predicate="identity.date_of_birth",
        value_type="date",
        privacy_class="identity",
    )
    r = resolve([dob, newer], "person:owner", "person.age", as_of=STAMP)
    assert r["state"] == "conflict" and "derived_value" not in r
    assert r["derived_from"] == [dob["fact_id"]]


def test_ingest_candidate_without_evidence_date_is_accepted(store):
    store.ingest_candidate(claim(date=None))
    r = store.read("person:owner", "employment.employer")
    assert r["state"] == "resolved"
    assert "unknown_source_date" in r["disclosures"]


def test_retracting_one_of_three_conflicts_keeps_the_remaining_conflict(store):
    confirmed(store)
    confirmed(store, value="Second Synthetic Org")
    third = confirmed(store, value="Third Synthetic Org")
    d = store.draft(
        draft(action="retract", value=third["value"], target_fact_ids=[third["fact_id"]])
    )
    store.confirm(d["draft_id"], CONFIRM)
    assert store.read("person:owner", "employment.employer")["state"] == "conflict"


def test_startup_fact_path_validation_in_process(tmp_path):
    import importlib
    import os

    base = {
        "MEMORY_FACTS_ENABLED": "true",
        "MEMORY_FACTS_WRITE_TOKEN": "synthetic-only",
        "SQLITE_PATH": str(tmp_path / "index.db"),
        "MEMORY_FACTS_SQLITE_PATH": str(tmp_path / "facts.db"),
    }
    original = {key: os.environ.get(key) for key in base}
    try:
        for path, message in [
            ("relative.db", "must be absolute"),
            (str(tmp_path / "index.db"), "must be separate"),
        ]:
            with patch.dict(os.environ, {**base, "MEMORY_FACTS_SQLITE_PATH": path}):
                with pytest.raises(ValueError, match=message):
                    importlib.reload(server)
        with patch.dict(os.environ, {**base, "MEMORY_FACTS_WRITE_TOKEN": ""}):
            with patch.object(server.logger, "warning") as warning:
                reloaded = importlib.reload(server)
            warning.assert_called_once()
            assert reloaded.FACTS_ENABLED and reloaded.FACTS_TOKEN == ""
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        importlib.reload(server)


def test_personal_names_from_fact_store(store, monkeypatch):
    from memory_store import crosslingual

    facts = [
        claim(
            901,
            source="owner_stated",
            predicate="identity.full_name",
            value="Érika (Rika) Vale",
            privacy_class="personal",
        ),
        claim(
            902,
            source="owner_stated",
            predicate="family.child",
            item_key="person:child_test",
            value="person:child_test",
            value_type="entity_ref",
            privacy_class="family",
        ),
        claim(
            903,
            source="owner_stated",
            subject="person:child_test",
            predicate="identity.full_name",
            value="Milo Vale",
            privacy_class="personal",
        ),
    ]
    with store._db() as db:
        for fact in facts:
            store._save(db, fact, "add", None)
    monkeypatch.setattr(server, "fact_store", store)
    monkeypatch.delenv("PERSONAL_FACT_NAMES", raising=False)
    monkeypatch.delenv("PERSONAL_FACT_NAMES_FILE", raising=False)
    crosslingual.set_personal_names_provider(server._personal_fact_names)
    try:
        assert crosslingual.personal_names() == frozenset({"erika", "rika", "vale", "milo"})
    finally:
        crosslingual.set_personal_names_provider(server._personal_fact_names)


def test_personal_name_provider_failure_and_absent():
    from memory_store import crosslingual

    try:
        crosslingual.set_personal_names_provider(None)
        assert crosslingual._fact_names() == frozenset()

        def fail():
            raise RuntimeError("unavailable")

        crosslingual.set_personal_names_provider(fail)
        assert crosslingual._fact_names() == frozenset()
    finally:
        crosslingual.set_personal_names_provider(server._personal_fact_names)


def test_personal_fact_names_unresolved(store, monkeypatch):
    facts = [
        claim(
            901,
            source="owner_stated",
            predicate="family.child",
            item_key="person:child_test",
            value="person:child_test",
            value_type="entity_ref",
            privacy_class="family",
        ),
    ]
    with store._db() as db:
        for fact in facts:
            store._save(db, fact, "add", None)
    monkeypatch.setattr(server, "fact_store", store)
    monkeypatch.setattr(store, "read", lambda *a, **k: {"state": "unresolved", "current": None})
    assert server._personal_fact_names() == []
    monkeypatch.setattr(
        store,
        "read",
        lambda *a, **k: {
            "state": "resolved",
            "current": {"status": "current", "value_type": "string", "value": "X"},
        },
    )
    assert server._personal_fact_names() == ["X"]


def test_personal_names_enumerate_family_set_keys(store, monkeypatch):
    facts = [
        claim(
            2001,
            source="owner_stated",
            predicate="identity.full_name",
            value="Avery Linden",
            privacy_class="personal",
        )
    ]
    for i, (predicate, key, subject, name) in enumerate(
        [
            ("family.spouse", "partner-slot", "person:partner", "Blair Linden"),
            ("family.child", "first-slot", "person:first", "Casey Linden"),
            ("family.child", "second-slot", "person:second", "Drew Linden"),
        ],
        1,
    ):
        facts.append(
            claim(
                2001 + i * 2,
                source="owner_stated",
                predicate=predicate,
                item_key=key,
                value=subject,
                value_type="entity_ref",
                privacy_class="family",
            )
        )
        facts.append(
            claim(
                2002 + i * 2,
                source="owner_stated",
                subject=subject,
                predicate="identity.full_name",
                value=name,
                privacy_class="personal",
            )
        )
    with store._db() as db:
        for fact in facts:
            store._save(db, fact, "add", None)
    monkeypatch.setattr(server, "fact_store", store)
    assert set(server._personal_fact_names()) == {
        "Avery Linden",
        "Blair Linden",
        "Casey Linden",
        "Drew Linden",
    }


def _doc(ref):
    return {"kind": "document", "ref": ref, "evidence_date": "2026-01-01"}


def _curated(ref):
    return {"kind": "curated_file", "ref": ref, "evidence_date": "2026-01-01"}


def test_fact_authority_sources_filter_and_documents(store, monkeypatch):
    from memory_store import authority

    owner_name = claim(
        3001,
        source="owner_stated",
        predicate="identity.full_name",
        value="Avery Linden",
        privacy_class="personal",
        evidence=[
            _doc("/docs/root/ids/passport.md"),
            _doc("ids/passport.md"),
            _curated("notes/registry.md"),
            _curated("notes/registry.md"),
            _curated("/abs/registry.md"),
            _curated("../outside.md"),
        ],
    )
    restricted = claim(
        3002,
        source="owner_stated",
        predicate="body.height",
        value=170,
        value_type="quantity",
        unit="cm",
        privacy_class="restricted",
        evidence=[_doc("ids/restricted.md"), _curated("notes/restricted.md")],
    )
    candidate = claim(
        3003,
        predicate="identity.sex",
        value="x",
        privacy_class="health",
        provenance=_doc("ids/candidate.md"),
        evidence=[_curated("notes/candidate.md")],
    )
    session_only = claim(
        3004, source="owner_stated", evidence=[{**_doc("../escape.md")}, _doc("/abs/x.md")]
    )
    link = claim(
        3005,
        source="owner_stated",
        predicate="family.child",
        item_key="person:kid",
        value="person:kid",
        value_type="entity_ref",
        privacy_class="family",
    )
    kid_name = claim(
        3006,
        source="owner_stated",
        subject="person:kid",
        predicate="identity.full_name",
        value="Casey Linden",
        privacy_class="personal",
        provenance=_doc("ids/kid-birth.md"),
    )
    with store._db() as db:
        for fact in (owner_name, restricted, candidate, session_only, link, kid_name):
            store._save(db, fact, "add", None)
        # A stored slot whose predicate left the registry is skipped, not fatal.
        db.execute(
            "INSERT INTO facts VALUES(?,?,?,?,?)",
            ("f_legacy", "person:owner", "legacy.gone", None, "{}"),
        )
    monkeypatch.setattr(server, "fact_store", store)
    monkeypatch.setenv("DOCUMENTS_ROOT", "/docs/root/")
    sources = server._fact_authority_sources()
    assert sources == [
        {
            "subject": "person:owner",
            "names": ["Avery Linden"],
            "documents": ["ids/passport.md"],
            "curated": ["notes/registry.md"],
        },
        {
            "subject": "person:kid",
            "names": ["Casey Linden"],
            "documents": ["ids/kid-birth.md"],
            "curated": [],
        },
    ]
    authority.set_sources_provider(server._fact_authority_sources)
    try:
        monkeypatch.setenv("AUTHORITY_PRIOR", "1")
        personal = {"paths": ["PROFILE.md"], "rank": 3}
        assert authority.settings("my passport height", personal)["doc_paths"] == [
            "ids/passport.md"
        ]
        assert authority.settings("my passport height", personal)["paths"] == [
            "PROFILE.md",
            "notes/registry.md",
            "ids/passport.md",
        ]
        assert authority.settings("Casey's birth date", personal)["curated_paths"] == []
        assert authority.settings("Casey's birth date", personal)["doc_paths"] == [
            "ids/kid-birth.md"
        ]
        assert authority.settings("my son's birth date", personal)["doc_paths"] == []
        assert authority.settings("Avery's son birth date", personal)["doc_paths"] == []
        assert authority.settings("Linden birth dates", personal)["doc_paths"] == []
    finally:
        authority.set_sources_provider(server._fact_authority_sources)


def test_fact_authority_sources_disabled_or_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "fact_store", FactStore(tmp_path / "absent.sqlite"))
    assert server._fact_authority_sources() == []
    monkeypatch.setattr(server, "fact_store", FactStore(tmp_path / "absent.sqlite", enabled=True))
    assert server._fact_authority_sources() == []


def test_api_confirm_invalidates_authority_cache(api):
    from memory_store import authority

    calls = []

    def provider():
        calls.append(1)
        return []

    authority.set_sources_provider(provider)
    try:
        authority.sources()
        authority.sources()
        assert len(calls) == 1
        d = api("POST", "/facts/drafts", draft())[1]
        assert (
            api("POST", "/facts/confirm", {"draft_id": d["draft_id"], "confirmation": CONFIRM})[0]
            == 200
        )
        authority.sources()
        assert len(calls) == 2
    finally:
        authority.set_sources_provider(server._fact_authority_sources)


# --- attest: document evidence on the current owner fact -----------------------------

DATED = "Identity/Passports/2025-03-14_Synthetic_Passport_Scan_Example.pdf"


def _ev(*refs, date="2025-03-14"):
    return [{"kind": "document", "ref": ref, "evidence_date": date} for ref in refs]


def attest(fact, *refs, **kw):
    payload = draft(action="attest", target_fact_ids=[fact["fact_id"]], evidence=_ev(*refs))
    payload.update(kw)
    return payload


def lifecycle(store):
    db = sqlite3.connect(store.path)
    try:
        return db.execute(
            "SELECT fact_id, action, prior_status, new_status FROM lifecycle ORDER BY seq"
        ).fetchall()
    finally:
        db.close()


def test_attest_dated_ref_was_flagged_by_bulk_screen_but_passes_ref_screen():
    from memory_store.facts import screen, screen_document_ref

    with pytest.raises(FactError, match="credential-like"):
        screen({"ref": DATED})
    screen_document_ref(DATED)


def test_attest_appends_evidence_without_changing_claim(store):
    fact = confirmed(store)
    d = store.draft(attest(fact, DATED, "Synthetic/b.pdf", DATED))
    validate("CaptureDraft", d)
    assert d["action"] == "attest" and d["target_fact_ids"] == [fact["fact_id"]]
    assert [e["ref"] for e in d["evidence"]] == [DATED, "Synthetic/b.pdf"]
    result = store.confirm(d["draft_id"], dict(CONFIRM, session_ref="session:synthetic#yes2"))
    assert result["action"] == "attest" and result["target_fact_ids"] == [fact["fact_id"]]
    updated = result["facts"][0]
    assert {k: v for k, v in updated.items() if k != "evidence"} == fact
    assert updated["evidence"] == [
        {"kind": "document", "ref": ref, "evidence_date": "2025-03-14", "extractor": "owner_attest"}
        for ref in (DATED, "Synthetic/b.pdf")
    ]
    assert store.read("person:owner", "employment.employer")["current"] == updated
    assert lifecycle(store)[-1] == (fact["fact_id"], "attest", "current", "current")
    # A second attest appends only unseen refs; repeating known refs is refused.
    again = store.draft(attest(fact, "Synthetic/b.pdf", "Synthetic/c.pdf"))
    assert [e["ref"] for e in again["evidence"]] == ["Synthetic/c.pdf"]
    store.confirm(again["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="already attested"):
        store.draft(attest(fact, DATED, "Synthetic/c.pdf"))
    final = store.read("person:owner", "employment.employer")["current"]
    assert [e["ref"] for e in final["evidence"]] == [DATED, "Synthetic/b.pdf", "Synthetic/c.pdf"]


def test_attest_static_dob_and_document_provenance_dedup(store):
    dob = confirmed(
        store,
        predicate="identity.date_of_birth",
        value="1990-01-01",
        value_type="date",
        privacy_class="identity",
    )
    readback = dict(
        predicate="identity.date_of_birth",
        value="1990-01-01",
        value_type="date",
        privacy_class="identity",
    )
    d = store.draft(attest(dob, evidence=_ev("Synthetic/birth.pdf", date=None), **readback))
    assert store.confirm(d["draft_id"], CONFIRM)["facts"][0]["fact_id"] == dob["fact_id"]
    # A ref already present as primary document provenance counts as attested.
    doc = claim(9, source="owner_stated", provenance=_doc("Synthetic/primary.pdf"))
    with store._db() as db:
        store._save(db, doc, "add")
    with pytest.raises(FactError, match="already attested"):
        store.draft(attest(doc, "Synthetic/primary.pdf"))


def test_attest_evidence_limit(store):
    fact = confirmed(store)
    d = store.draft(attest(fact, *(f"Synthetic/{n}.pdf" for n in range(19))))
    store.confirm(d["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="evidence limit"):
        store.draft(attest(fact, "Synthetic/x.pdf", "Synthetic/y.pdf"))
    last = store.draft(attest(fact, "Synthetic/19.pdf", "Synthetic/0.pdf"))
    assert len(store.confirm(last["draft_id"], CONFIRM)["facts"][0]["evidence"]) == 20
    with pytest.raises(FactError):
        store.draft(attest(fact, *(f"Synthetic/n{n}.pdf" for n in range(21))))


@pytest.mark.parametrize(
    "ref",
    [
        "/abs/Synthetic.pdf",
        "~/Synthetic.pdf",
        "../Synthetic.pdf",
        "a/../Synthetic.pdf",
        "./Synthetic.pdf",
        "a/./Synthetic.pdf",
        "a//Synthetic.pdf",
        "a/",
        "a\\Synthetic.pdf",
        "C:/Synthetic.pdf",
        "https://example.invalid/Synthetic.pdf",
        " Synthetic.pdf",
        "a/ Synthetic.pdf",
        "a\u200bSynthetic.pdf",
        "a\nSynthetic.pdf",
        "x" * 513,
    ],
)
def test_attest_rejects_non_relative_or_unsafe_refs(store, ref):
    fact = confirmed(store)
    with pytest.raises(FactError):
        store.draft(attest(fact, ref))
    assert store._drafts == {}


@pytest.mark.parametrize(
    "ref",
    [
        "Scans/ghp_FAKEONLYsyntheticTOKEN123.pdf",
        "Scans/sk-FAKEONLYsynthetic.pdf",
        "Scans/github_pat_FAKEONLY.pdf",
        "Scans/eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0.c2lnbmF0dXJl",
        "Scans/Ab3dEf5hIj7lMn9pQr1tUv3wXy5zAb7cDe9fGh.pdf",
        "Scans/Ab3dEf5hIj7l-Mn9pQr1tUv3w_Xy5zAb7cDe9fGh.pdf",
        "Scans/2025-01-01_Ab3dEf5hIj7lMn9pQr1tUv3w.pdf",
        "Scans/" + "a1" * 20 + ".pdf",
        "Scans/JBSWY3DPEHPK3PXP.pdf",
        "Scans/password-list.pdf",
        "Scans/my api key.pdf",
        "Scans/recovery code.pdf",
        "Scans/-----BEGIN RSA PRIVATE KEY-----.pdf",
    ],
)
def test_attest_ref_secrets_still_rejected(store, ref):
    fact = confirmed(store)
    before = Path(store.path).read_bytes()
    with pytest.raises(FactError, match="credential-like"):
        store.draft(attest(fact, ref))
    assert store._drafts == {} and Path(store.path).read_bytes() == before


def test_attest_other_fields_keep_full_screen(store):
    fact = confirmed(store)
    # The same dated path outside a document ref is still treated as opaque.
    for payload in (
        attest(fact, "Synthetic/a.pdf", value=DATED),
        attest(fact, "Synthetic/a.pdf", value="Ab3dEf5hIj7lMn9pQr1tUv3wXy5zAb7cDe9fGh"),
        attest(fact, "Synthetic/a.pdf", item_key="sk-FAKEONLYsynthetic"),
        attest(fact, evidence=[{**_ev("Synthetic/a.pdf")[0], "excerpt": "x"}]),
        attest(fact, evidence=[{**_ev("Synthetic/a.pdf")[0], "note": "password"}]),
    ):
        with pytest.raises(FactError, match="credential-like|excerpts"):
            store.draft(payload)
    assert store._drafts == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence": []},
        {"evidence": None},
        {"target_fact_ids": None},
        {"target_fact_ids": ["f_00000001", "f_00000002"]},
        {"evidence": [{"kind": "session", "ref": "Synthetic/a.pdf"}]},
        {"evidence": [{"kind": "document"}]},
        {"evidence": [{"kind": "document", "ref": "Synthetic/a.pdf", "evidence_date": "x"}]},
        {"evidence": [{"kind": "document", "ref": "Synthetic/a.pdf", "locator": "p1"}]},
        {"evidence": ["Synthetic/a.pdf"]},
    ],
)
def test_attest_schema_fail_closed(store, changes):
    fact = confirmed(store)
    payload = attest(fact, "Synthetic/a.pdf")
    for key, value in changes.items():
        if value is None:
            payload.pop(key)
        else:
            payload[key] = value
    with pytest.raises(FactError):
        store.draft(payload)


@pytest.mark.parametrize("action", ["add", "replace", "end", "retract"])
def test_evidence_only_allowed_on_attest(store, action):
    fact = confirmed(store)
    payload = attest(fact, "Synthetic/a.pdf", action=action, valid_to="2026-12-01")
    if action in {"add", "replace"}:
        payload.pop("target_fact_ids")
    with pytest.raises(FactError):
        store.draft(payload)


def test_attest_target_rules(tmp_path, store):
    with pytest.raises(FactError, match="no target facts"):
        store.draft(attest(claim(), "Synthetic/a.pdf"))
    fact = confirmed(store)
    for payload, message in (
        (attest(claim(77), "Synthetic/a.pdf"), "current owner-stated"),
        (attest(fact, "Synthetic/a.pdf", value="Other Org"), "must match"),
        (attest(fact, "Synthetic/a.pdf", valid_from="2026-01-01"), "must match"),
        (attest(fact, "Synthetic/a.pdf", privacy_class="restricted"), "must match"),
        (attest(fact, "Synthetic/a.pdf", valid_to="2026-12-01"), "lifecycle"),
    ):
        with pytest.raises(FactError, match=message):
            store.draft(payload)
    candidate = claim(5, predicate="identity.sex", value="x", privacy_class="health")
    store.ingest_candidate(candidate)
    with pytest.raises(FactError, match="current owner-stated"):
        store.draft(
            attest(
                candidate,
                "Synthetic/a.pdf",
                predicate="identity.sex",
                value="x",
                privacy_class="health",
            )
        )
    ended = confirmed(
        store,
        predicate="identity.full_name",
        value="Avery Linden",
        privacy_class="personal",
        valid_from="2020-01-01",
    )
    end = store.draft(
        draft(
            action="end",
            target_fact_ids=[ended["fact_id"]],
            predicate="identity.full_name",
            value="Avery Linden",
            privacy_class="personal",
            valid_from="2020-01-01",
            valid_to="2026-01-01",
        )
    )
    store.confirm(end["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="current owner-stated"):
        store.draft(
            attest(
                ended,
                "Synthetic/a.pdf",
                predicate="identity.full_name",
                value="Avery Linden",
                privacy_class="personal",
                valid_from="2020-01-01",
            )
        )


def test_attest_stale_target_at_confirm(store):
    fact = confirmed(
        store,
        predicate="identity.full_name",
        value="Avery Linden",
        privacy_class="personal",
        valid_from="2020-01-01",
    )
    readback = dict(
        predicate="identity.full_name",
        value="Avery Linden",
        privacy_class="personal",
        valid_from="2020-01-01",
    )
    first = store.draft(attest(fact, "Synthetic/a.pdf", **readback))
    twin = store.draft(attest(fact, "Synthetic/a.pdf", **readback))
    store.confirm(first["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="already attested"):
        store.confirm(twin["draft_id"], CONFIRM)
    stale = store.draft(attest(fact, "Synthetic/b.pdf", **readback))
    replace = store.draft(
        draft(
            action="replace",
            predicate="identity.full_name",
            value="Avery Example",
            privacy_class="personal",
            valid_from="2026-01-01",
        )
    )
    store.confirm(replace["draft_id"], CONFIRM)
    with pytest.raises(FactError, match="target changed"):
        store.confirm(stale["draft_id"], CONFIRM)
    history = store.read("person:owner", "identity.full_name", include_history=True)
    old = next(f for f in history["historical"] if f["fact_id"] == fact["fact_id"])
    assert [e["ref"] for e in old["evidence"]] == ["Synthetic/a.pdf"]


def test_save_evidence_append_is_prefix_only_and_claim_immutable(store):
    fact = confirmed(store)
    d = store.draft(attest(fact, "Synthetic/a.pdf", "Synthetic/b.pdf"))
    attested = store.confirm(d["draft_id"], CONFIRM)["facts"][0]
    for evidence in (
        attested["evidence"][:1],
        attested["evidence"][::-1],
        attested["evidence"],
        [*attested["evidence"][1:], *_ev("Synthetic/c.pdf", "Synthetic/d.pdf")],
    ):
        with store._db() as db, pytest.raises(FactError, match="appended"):
            store._save(db, {**attested, "evidence": evidence}, "attest", append_evidence=True)
    grown = {**attested, "evidence": [*attested["evidence"], *_ev("Synthetic/c.pdf")]}
    with store._db() as db, pytest.raises(FactError, match="immutable"):
        store._save(db, {**grown, "value": "Other Org"}, "attest", append_evidence=True)
    # Without the attest mode, evidence stays immutable like every claim field.
    with store._db() as db, pytest.raises(FactError, match="immutable"):
        store._save(db, grown, "attest")


def test_attest_document_index_provider(store):
    fact = confirmed(store)
    seen = []

    def indexed(ref):
        seen.append(ref)
        return ref != "Synthetic/missing.pdf"

    store.document_exists = indexed
    with pytest.raises(FactError, match="not in documents index"):
        store.draft(attest(fact, "Synthetic/a.pdf", "Synthetic/missing.pdf"))
    assert store.draft(attest(fact, "Synthetic/a.pdf"))["evidence"][0]["ref"] == "Synthetic/a.pdf"
    assert seen == ["Synthetic/a.pdf", "Synthetic/missing.pdf", "Synthetic/a.pdf"]

    def broken(ref):
        raise sqlite3.OperationalError("synthetic: index unavailable")

    store.document_exists = broken
    with pytest.raises(FactError, match="index unavailable"):
        store.draft(attest(fact, "Synthetic/a.pdf"))


def _curated_ev(*refs):
    return [{"kind": "curated_file", "ref": ref, "evidence_date": None} for ref in refs]


def test_attest_curated_file_evidence(store):
    fact = confirmed(store)
    seen = []

    def workspace(ref):
        seen.append(ref)
        return ref != "notes/missing.md"

    store.curated_file_exists = workspace
    store.document_exists = lambda ref: True
    with pytest.raises(FactError, match="curated_file not in workspace index"):
        store.draft(attest(fact, evidence=_curated_ev("notes/missing.md")))
    for ref in ("/abs/notes.md", "../notes.md", "notes//a.md"):
        with pytest.raises(FactError, match="invalid document ref"):
            store.draft(attest(fact, evidence=_curated_ev(ref)))
    # The same path as a document and as a curated file are distinct evidence items.
    evidence = [*_curated_ev("notes/registry.md", "notes/registry.md"), *_ev("notes/registry.md")]
    d = store.draft(attest(fact, evidence=evidence))
    assert [(e["kind"], e["ref"]) for e in d["evidence"]] == [
        ("curated_file", "notes/registry.md"),
        ("document", "notes/registry.md"),
    ]
    result = store.confirm(d["draft_id"], CONFIRM)
    attested = result["facts"][0]
    assert attested["fact_id"] == fact["fact_id"] and attested["value"] == fact["value"]
    assert {(e["kind"], e["extractor"]) for e in attested["evidence"]} == {
        ("curated_file", "owner_attest"),
        ("document", "owner_attest"),
    }
    with pytest.raises(FactError, match="already attested"):
        store.draft(attest(attested, evidence=_curated_ev("notes/registry.md")))
    assert "notes/missing.md" in seen

    def broken(ref):
        raise sqlite3.OperationalError("synthetic: index unavailable")

    store.curated_file_exists = broken
    with pytest.raises(FactError, match="workspace index unavailable"):
        store.draft(attest(attested, evidence=_curated_ev("notes/other.md")))
    store.curated_file_exists = None
    assert store.draft(attest(attested, evidence=_curated_ev("notes/other.md")))["evidence"] == [
        {"kind": "curated_file", "ref": "notes/other.md", "evidence_date": None}
    ]


def test_attest_curated_ref_screen(store):
    fact = confirmed(store)
    # A dated curated path passes the path-aware screen; secrets in it do not.
    dated = "notes/2025-03-14_Synthetic_Registry_Example_Notes.md"
    assert store.draft(attest(fact, evidence=_curated_ev(dated)))["evidence"][0]["ref"] == dated
    store._drafts.clear()
    with pytest.raises(FactError, match="credential-like"):
        store.draft(attest(fact, evidence=_curated_ev("notes/ghp_FAKEONLYsynthetic.md")))


def test_server_document_index_lookup(tmp_path):
    from memory_store.sqlite_store import SQLiteStore

    index = SQLiteStore(tmp_path / "documents.db")
    index.db.execute("INSERT INTO files VALUES(?,?)", (DATED, "0" * 64))
    index.db.commit()
    lookup_ref = server._document_index_lookup(index)
    try:
        assert lookup_ref(DATED) is True
        assert lookup_ref("Synthetic/absent.pdf") is False
    finally:
        index.db.close()


def test_ingest_candidate_with_dated_document_ref_passes_and_secrets_fail(store):
    fact = claim(provenance=_doc(DATED), evidence=_ev("Synthetic/2025-01-01_Other_Example_Doc.pdf"))
    store.ingest_candidate(fact)
    assert store.read("person:owner", "employment.employer")["current"] == fact
    for bad in (
        claim(2, provenance=_doc("Scans/ghp_FAKEONLYsyntheticTOKEN123.pdf")),
        # Absolute (invalid-shape) refs keep the whole-payload screen.
        claim(3, provenance=_doc("/abs/" + DATED)),
    ):
        with pytest.raises(FactError, match="credential-like"):
            store.ingest_candidate(bad)


def test_api_attest_confirm_feeds_authority_sources(api, store, monkeypatch):
    from memory_store import authority

    name = dict(
        predicate="identity.full_name",
        value="Avery Linden",
        privacy_class="personal",
        valid_from="2020-01-01",
    )
    d = api("POST", "/facts/drafts", draft(**name))[1]
    fact = api("POST", "/facts/confirm", {"draft_id": d["draft_id"], "confirmation": CONFIRM})[1][
        "facts"
    ][0]
    assert api("POST", "/facts/end", attest(fact, DATED, **name))[0] == 400
    status, d = api("POST", "/facts/drafts", attest(fact, DATED, **name))
    assert status == 200 and d["evidence"][0]["ref"] == DATED
    calls = []
    authority.set_sources_provider(lambda: calls.append(1) or [])
    try:
        authority.sources()
        status, result = api(
            "POST", "/facts/confirm", {"draft_id": d["draft_id"], "confirmation": CONFIRM}
        )
        assert status == 200 and result["facts"][0]["fact_id"] == fact["fact_id"]
        authority.sources()
        assert len(calls) == 2
    finally:
        authority.set_sources_provider(server._fact_authority_sources)
    monkeypatch.setenv("DOCUMENTS_ROOT", "/docs/root")
    assert server._fact_authority_sources() == [
        {"subject": "person:owner", "names": ["Avery Linden"], "documents": [DATED], "curated": []}
    ]
