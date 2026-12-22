"""Audience (private/group) filter for memory search.

Synthetic session keys and markers only; no personal data.
"""

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import fixture_harness as fh  # noqa: E402

SRC = Path(__file__).parents[1] / "src"

DIRECT = "sessions/2026/2026-01/agent:main:telegram:direct:u1-1.md"
DASH = "sessions/2026/2026-01/agent:main:dashboard:d1-1.md"
MAIN = "sessions/2026/2026-01/agent:main:main-1.md"
CRON = "sessions/2026/2026-01/agent:main:cron:job1-1.md"
GROUP = "sessions/2026/2026-01/agent:main:telegram:group:g1-1.md"
TOPIC = "sessions/2026/2026-01/agent:main:telegram:group:g1:topic:7-1.md"
CHANNEL = "sessions/2026/2026-01/agent:main:discord:channel:c1-1.md"
UNKNOWN = "misc/unparseable-shape.md"


def key_of(path):
    return Path(path).stem.rsplit("-", 1)[0]


def paths(payload):
    return {row["path"] for row in payload["results"]}


class PureHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.svc = fh.ScratchService(SRC, cls.tmp.name, main_db=str(Path(cls.tmp.name) / "m.db"))
        cls.server = cls.svc.server

    @classmethod
    def tearDownClass(cls):
        cls.svc.close()
        cls.tmp.cleanup()

    def test_group_session_path_detection(self):
        is_group = self.server.is_group_session_path
        for path in (GROUP, TOPIC, CHANNEL, GROUP.upper()):
            self.assertTrue(is_group(path), path)
        for path in (DIRECT, DASH, MAIN, CRON, UNKNOWN, "", None):
            self.assertFalse(is_group(path), path)
        # "group" inside an identifier is not a segment.
        self.assertFalse(is_group("sessions/agent:main:telegram:direct:groupie-1.md"))

    def test_resolve_audience_and_env_default(self):
        s = self.server
        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("AUDIENCE_DEFAULT", None)
            self.assertEqual(s.default_audience(), "private")
            self.assertEqual(s.resolve_audience(None), "private")
            self.assertEqual(s.resolve_audience("  "), "private")
            self.assertEqual(s.resolve_audience(" GROUP "), "group")
            self.assertEqual(s.resolve_audience("private"), "private")
            with self.assertRaises(ValueError):
                s.resolve_audience("everyone")
            os.environ["AUDIENCE_DEFAULT"] = "group"
            self.assertEqual(s.resolve_audience(None), "group")
            # An explicit private request still wins over a group default.
            self.assertEqual(s.resolve_audience("private"), "private")
            os.environ["AUDIENCE_DEFAULT"] = "bogus"
            self.assertEqual(s.default_audience(), "group")  # fail closed

    def test_row_filters(self):
        s = self.server
        private = s.audience_row_filter("private", "archive")
        group_archive = s.audience_row_filter("group", "archive")
        group_other = s.audience_row_filter("group", "main")
        self.assertTrue(private({"path": DIRECT}))
        self.assertFalse(private({"path": GROUP}))
        self.assertTrue(private({}))
        self.assertTrue(group_archive({"path": CHANNEL}))
        self.assertFalse(group_archive({"path": DIRECT}))
        self.assertFalse(group_archive({"path": UNKNOWN}))
        self.assertFalse(group_archive({}))
        self.assertFalse(group_other({"path": GROUP}))

    def test_fetch_filtered_overfetches_until_enough_or_exhausted(self):
        s = self.server
        corpus = [{"path": GROUP}] * 40 + [{"path": DIRECT, "n": i} for i in range(5)]
        calls = []

        def fetch(n):
            calls.append(n)
            return corpus[:n]

        keep = s.audience_row_filter("private")
        self.assertEqual(len(s._fetch_filtered(fetch, 3, keep)), 3)
        self.assertGreater(len(calls), 1)  # first page held only excluded rows
        calls.clear()
        self.assertEqual(len(s._fetch_filtered(fetch, 10, keep)), 5)  # exhausted lane
        calls.clear()
        self.assertEqual(s._fetch_filtered(fetch, 3, None), corpus[:3])
        self.assertEqual(calls, [3])  # no filter: single fetch, unchanged behaviour
        with patch.object(s, "AUDIENCE_MAX_FETCH", 8):
            calls.clear()
            self.assertEqual(s._fetch_filtered(fetch, 3, keep), [])  # capped, never unbounded
            self.assertLessEqual(max(calls), 8)


class AudienceServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def boot(self, env=None, mail=False):
        svc = fh.ScratchService(
            SRC,
            self.dir,
            main_db=str(self.dir / "m.db"),
            archive_db=str(self.dir / "a.db"),
            documents_db=str(self.dir / "d.db"),
            mail_db=str(self.dir / "mail.db") if mail else None,
            env=env,
        )
        self.addCleanup(svc.close)
        return svc

    def seed(self, svc, marker="zorplex"):
        stores = svc.stores()
        for path in (DIRECT, DASH, MAIN, CRON, GROUP, TOPIC, CHANNEL):
            fh.seed_markdown(
                stores["archive"],
                path,
                fh.session_markdown(
                    key_of(path), [("User", "2026-01-01 10:00", f"{marker} {key_of(path)}")]
                ),
            )
        fh.seed_markdown(stores["archive"], UNKNOWN, f"# Odd\n\n{marker} unknown shape")
        fh.seed_markdown(stores["main"], "memory/note.md", f"# Note\n\n{marker} workspace")
        fh.seed_document(stores["documents"], "shared/doc.md", f"# Doc\n\n{marker} document")
        return stores

    def test_private_excludes_group_and_channel_transcripts_keeps_the_rest(self):
        svc = self.boot()
        self.seed(svc)
        payload, _ = svc.search("zorplex", audience="private")
        got = paths(payload)
        self.assertTrue(
            {DIRECT, DASH, MAIN, CRON, UNKNOWN, "memory/note.md", "shared/doc.md"} <= got
        )
        self.assertFalse(got & {GROUP, TOPIC, CHANNEL})

    def test_group_gets_only_group_and_channel_archive_rows(self):
        svc = self.boot()
        self.seed(svc)
        payload, _ = svc.search("zorplex", audience="group")
        self.assertEqual(paths(payload), {GROUP, TOPIC, CHANNEL})
        self.assertEqual(payload["coverage"]["main"], "not_searched")
        self.assertEqual(payload["coverage"]["documents"], "not_searched")
        self.assertEqual(payload["coverage"]["archive"], "searched")
        self.assertTrue(any("audience=group" in w for w in payload["warnings"]))

    def test_group_scope_main_and_documents_are_empty(self):
        svc = self.boot()
        self.seed(svc)
        for scope in ("main", "documents"):
            payload, _ = svc.search("zorplex", scope=scope, audience="group")
            self.assertEqual(payload["results"], [], scope)

    def test_group_mail_is_excluded_even_with_valid_token(self):
        svc = self.boot(mail=True)
        fh.seed_mail(
            svc.stores()["mail"],
            "mail/1.md",
            "# Scan\n\nflimbork letter",
            subject="s",
            sender="x@example.invalid",
            date="2026-01-01",
        )
        private, _ = svc.search("flimbork", scope="mail", audience="private")
        self.assertEqual([r["path"] for r in private["results"]], ["mail/1.md"])
        group, _ = svc.search("flimbork", scope="mail", audience="group")
        self.assertEqual(group["results"], [])
        self.assertEqual(group["coverage"]["mail"], "not_searched")
        everything, _ = svc.search("flimbork", audience="group")
        self.assertNotIn("mail/1.md", paths(everything))

    def test_group_scope_documents_without_documents_store_is_empty_not_error(self):
        svc = fh.ScratchService(
            SRC, self.dir, main_db=str(self.dir / "m.db"), archive_db=str(self.dir / "a.db")
        )
        self.addCleanup(svc.close)
        payload, _ = svc.search("zorplex", scope="documents", audience="group")
        self.assertEqual(payload["results"], [])

    def test_unknown_archive_shapes_fail_closed_for_group(self):
        svc = self.boot()
        stores = svc.stores()
        for path in (UNKNOWN, "sessions/unparseable.md", "agent:main:telegram:direct:x.md"):
            fh.seed_markdown(stores["archive"], path, "# T\n\nquorbel text")
        payload, _ = svc.search("quorbel", audience="group")
        self.assertEqual(payload["results"], [])

    def test_filter_is_applied_before_limit(self):
        svc = self.boot()
        stores = svc.stores()
        # Many strongly matching group transcripts must not starve the one direct transcript
        # (and the reverse) when the caller asks for a tiny limit.
        for i in range(30):
            fh.seed_markdown(
                stores["archive"],
                f"sessions/2026/2026-01/agent:main:telegram:group:g{i}-1.md",
                "# G\n\n" + "vorlune " * 20,
            )
        fh.seed_markdown(stores["archive"], DIRECT, "# D\n\nvorlune once")
        private, _ = svc.search("vorlune", limit=1, audience="private")
        self.assertEqual([r["path"] for r in private["results"]], [DIRECT])
        for i in range(30):
            fh.seed_markdown(
                stores["archive"],
                f"sessions/2026/2026-01/agent:main:telegram:direct:p{i}-1.md",
                "# P\n\n" + "kelvane " * 20,
            )
        fh.seed_markdown(stores["archive"], GROUP, "# G\n\nkelvane once")
        group, _ = svc.search("kelvane", limit=1, audience="group")
        self.assertEqual([r["path"] for r in group["results"]], [GROUP])

    def test_omitted_audience_follows_audience_default_env(self):
        svc = self.boot()
        self.seed(svc)
        omitted, _ = svc.search("zorplex")
        self.assertIn(DIRECT, paths(omitted))  # default private (backward compatible)
        self.assertNotIn(GROUP, paths(omitted))
        svc.close()
        svc2 = self.boot(env={"AUDIENCE_DEFAULT": "group"})
        omitted, _ = svc2.search("zorplex")
        self.assertEqual(paths(omitted), {GROUP, TOPIC, CHANNEL})
        explicit, _ = svc2.search("zorplex", audience="private")
        self.assertIn(DIRECT, paths(explicit))

    def test_invalid_audience_is_rejected(self):
        svc = self.boot()
        payload, _ = svc.search("zorplex", audience="admin")
        self.assertIn("400", payload["error"])

    def http_get(self, svc, path):
        try:
            with urllib.request.urlopen(svc.base + path, timeout=30) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)

    def test_legacy_endpoints_apply_audience(self):
        svc = self.boot()
        self.seed(svc)
        status, body = self.http_get(svc, "/archive/search?q=zorplex&audience=private")
        self.assertEqual(status, 200)
        self.assertFalse({r["path"] for r in body["results"]} & {GROUP, TOPIC, CHANNEL})
        self.assertIn(DIRECT, {r["path"] for r in body["results"]})
        status, body = self.http_get(svc, "/archive/search?q=zorplex&audience=group")
        self.assertEqual({r["path"] for r in body["results"]}, {GROUP, TOPIC, CHANNEL})
        for endpoint in ("/search", "/documents/search"):
            status, body = self.http_get(svc, f"{endpoint}?q=zorplex&audience=group")
            self.assertEqual((status, body["results"]), (200, []), endpoint)
            status, body = self.http_get(svc, f"{endpoint}?q=zorplex&audience=private")
            self.assertEqual(status, 200)
            self.assertTrue(body["results"], endpoint)
        status, body = self.http_get(svc, "/search?q=zorplex&audience=nope")
        self.assertEqual(status, 400)
        # Filter state never leaks into the next request on the same handler.
        status, body = self.http_get(svc, "/archive/search?q=zorplex")
        self.assertIn(DIRECT, {r["path"] for r in body["results"]})


if __name__ == "__main__":
    unittest.main()
