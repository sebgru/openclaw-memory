import copy
import json
import os
import sys
import time
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_store import nimble, server

ROWS = [
    {
        "id": "a",
        "text": "alpha",
        "path": "a.md",
        "heading": "H1",
        "line": 1,
        "score": 0.9,
        "lexical_evidence": 0,
        "semantic_similarity": 0.3,
        "exact_match": False,
    },
    {
        "id": "b",
        "text": "bravo",
        "path": "b.md",
        "heading": "H2",
        "line": 2,
        "score": 0.8,
        "lexical_evidence": 0,
        "semantic_similarity": 0.3,
        "exact_match": True,
    },
    {
        "id": "c",
        "text": "charlie",
        "path": "c.md",
        "heading": "H3",
        "line": 3,
        "score": 0.7,
        "lexical_evidence": 0,
        "semantic_similarity": 0.3,
        "exact_match": False,
    },
    {
        "id": "d",
        "text": "delta",
        "path": "d.md",
        "heading": "H4",
        "line": 4,
        "score": 0.6,
        "lexical_evidence": 0,
        "semantic_similarity": 0.3,
        "exact_match": False,
    },
]


class Stub(BaseHTTPRequestHandler):
    mode = "ok"
    calls = 0

    def do_POST(self):
        cls = type(self)
        cls.calls += 1
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        if cls.mode == "timeout":
            time.sleep(0.6)
        score = next(
            (
                p
                for text, p in (("alpha", 0.1), ("charlie", 0.9), ("delta", 0.4))
                if text in body.get("state", "")
            ),
            0.2,
        )
        answer = {
            "answers": {
                "relevance": {
                    "type": "choice",
                    "choice": "relevant",
                    "probabilities": {"relevant": score, "not_relevant": 1 - score},
                }
            }
        }
        code, payload = 200, answer
        if cls.mode == "http500":
            code = 500
        elif cls.mode == "malformed":
            payload = {"nope": 1}
        elif cls.mode == "late_bad" and cls.calls >= 2:
            payload = {
                "answers": {
                    "relevance": {
                        "type": "choice",
                        "choice": "relevant",
                        "probabilities": {"relevant": "bad"},
                    }
                }
            }
        data = b"not json" if cls.mode == "garbage" else json.dumps(payload).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class NimbleRerankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        cls.stub.requests = []
        Thread(target=cls.stub.serve_forever, daemon=True).start()
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.stub.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.stub.shutdown()

    def setUp(self):
        nimble._reset_state()
        self.addCleanup(nimble._reset_state)
        warm = mock.patch.object(nimble, "_start_warm")
        self.warm = warm.start()
        self.addCleanup(warm.stop)
        Stub.mode, Stub.calls = "ok", 0
        self.stub.requests.clear()
        self.saved = (
            server.hybrid_search,
            server.archive_store,
            server.documents_store,
        )
        server.hybrid_search = lambda *a, **k: copy.deepcopy(ROWS)
        server.archive_store = server.documents_store = None
        for name in (
            "NIMBLE_RERANK_URL",
            "NIMBLE_RERANK_TIMEOUT",
            "NIMBLE_RERANK_MAX_CANDIDATES",
            "NIMBLE_RERANK_COOLDOWN",
        ):
            os.environ.pop(name, None)

    def tearDown(self):
        server.hybrid_search, server.archive_store, server.documents_store = self.saved
        for name in (
            "NIMBLE_RERANK_URL",
            "NIMBLE_RERANK_TIMEOUT",
            "NIMBLE_RERANK_MAX_CANDIDATES",
            "NIMBLE_RERANK_COOLDOWN",
        ):
            os.environ.pop(name, None)

    def search(self):
        c = HTTPConnection(*self.http.server_address)
        c.request("GET", "/unified/search?scope=main&q=zeta")
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def enable(self, timeout="8"):
        os.environ["NIMBLE_RERANK_URL"] = self.url
        os.environ["NIMBLE_RERANK_TIMEOUT"] = timeout

    def ids(self, payload):
        return [r["path"][0] for r in payload["results"]]

    def without_rerank(self, payload):
        """The payload minus the rerank status and its failure warning."""
        kept = {k: v for k, v in payload.items() if k != "rerank"}
        warnings = [w for w in kept.pop("warnings", []) if not w.startswith("rerank: ")]
        return {**kept, "warnings": warnings} if warnings else kept

    def test_default_off_makes_no_calls_and_matches_baseline(self):
        status, baseline = self.search()
        self.assertEqual(status, 200)
        self.assertEqual(Stub.calls, 0)
        self.assertEqual(self.ids(baseline), ["a", "b", "c", "d"])
        self.assertNotIn("rerank", baseline)
        os.environ["NIMBLE_RERANK_URL"] = ""
        self.assertEqual(self.search()[1], baseline)
        self.assertEqual(Stub.calls, 0)

    def test_non_local_endpoint_is_ignored(self):
        _, baseline = self.search()
        for url in ("http://example.com/rerank", "https://127.0.0.1/rerank"):
            os.environ["NIMBLE_RERANK_URL"] = url
            self.assertEqual(self.search()[1], baseline)
        self.assertEqual(Stub.calls, 0)

    def test_success_preserves_exact_precedence_and_provenance(self):
        _, baseline = self.search()
        self.enable()
        status, payload = self.search()
        self.assertEqual(status, 200)
        self.assertEqual(Stub.calls, 3)  # Exact candidate "b" is never sent to Nimble.
        self.assertEqual(self.ids(payload), ["b", "c", "d", "a"])
        self.assertEqual(payload["rerank"]["status"], "applied")
        self.assertEqual(payload["rerank"]["candidates"], 3)
        self.assertIsInstance(payload["rerank"]["ms"], int)
        self.assertEqual([r["model"] for r in self.stub.requests], ["nimble:9b"] * 3)
        self.assertTrue(
            all(request["state"].startswith("Query:\n") for request in self.stub.requests)
        )
        self.assertTrue(
            all(
                request["questions"]["relevance"]["type"] == "choice"
                for request in self.stub.requests
            )
        )
        by_id = {r["path"][0]: r for r in baseline["results"]}
        for item in payload["results"]:
            original = by_id[item["path"][0]]
            if os.getenv("UNIFIED_FUSION_MODE", "legacy") == "legacy":
                self.assertEqual(item, original)
            else:
                self.assertEqual(
                    {k: v for k, v in item.items() if k != "score"},
                    {k: v for k, v in original.items() if k != "score"},
                )
                self.assertGreater(item["score"], 0)
        self.assertEqual(payload["coverage"], baseline["coverage"])
        self.assertEqual(payload.get("low_confidence"), baseline.get("low_confidence"))

    def test_exact_precedence_applies_even_when_only_one_non_exact_candidate_is_scored(
        self,
    ):
        server.hybrid_search = lambda *a, **k: copy.deepcopy(ROWS[:2])
        self.enable()
        status, payload = self.search()
        self.assertEqual(status, 200)
        self.assertEqual(self.ids(payload), ["b", "a"])
        self.assertEqual(Stub.calls, 0)
        self.assertEqual(payload["rerank"], {"status": "skipped", "candidates": 1})

    def test_candidate_cap_and_unscored_tail(self):
        os.environ["NIMBLE_RERANK_MAX_CANDIDATES"] = "2"
        self.enable()
        status, payload = self.search()
        self.assertEqual(status, 200)
        self.assertEqual(Stub.calls, 2)
        self.assertEqual(self.ids(payload), ["b", "c", "a", "d"])

    def test_failures_fall_back_to_exact_baseline(self):
        _, baseline = self.search()
        self.enable(timeout="0.05")
        for mode in ("timeout", "http500", "malformed", "late_bad", "garbage"):
            with self.subTest(mode=mode):
                nimble._reset_state()
                Stub.mode, Stub.calls = mode, 0
                started = time.monotonic()
                with self.assertLogs("memory_store.nimble", "WARNING"):
                    status, payload = self.search()
                self.assertLess(time.monotonic() - started, 0.55)
                self.assertEqual(status, 200)
                self.assertEqual(self.without_rerank(payload), baseline)
                self.assertEqual(payload["rerank"]["status"], "failed")
                expected = "deadline" if mode == "timeout" else "error"
                self.assertEqual(payload["rerank"]["reason"], expected)
                # The next request inside the cooldown window is labelled as such.
                status, payload = self.search()
                self.assertEqual(self.without_rerank(payload), baseline)
                self.assertEqual(payload["rerank"]["status"], "cooldown")

    def test_transport_error_falls_back(self):
        _, baseline = self.search()
        self.stub.shutdown()
        self.stub.server_close()
        try:
            self.enable()
            payload = self.search()[1]
            self.assertEqual(self.without_rerank(payload), baseline)
            self.assertEqual(payload["rerank"]["status"], "failed")
            self.assertIn(
                "rerank: failed; results are in search order (not reranked)", payload["warnings"]
            )
        finally:
            type(self).stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
            type(self).stub.requests = []
            Thread(target=type(self).stub.serve_forever, daemon=True).start()
            type(self).url = f"http://127.0.0.1:{type(self).stub.server_address[1]}"


class FakeResponse:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body

    def read(self, _size):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class NimbleUnitTests(unittest.TestCase):
    BASE_URL = "http://127.0.0.1:9"
    ENDPOINT = BASE_URL + "/v1/systemone"
    ENV = (
        "NIMBLE_RERANK_URL",
        "NIMBLE_RERANK_TIMEOUT",
        "NIMBLE_RERANK_MAX_CANDIDATES",
        "NIMBLE_RERANK_COOLDOWN",
        "NIMBLE_RERANK_KEEP_ALIVE",
        "NIMBLE_RERANK_CONCURRENCY",
        "NIMBLE_RERANK_MAX_PASSAGE_CHARS",
    )

    def setUp(self):
        nimble._reset_state()
        self.addCleanup(nimble._reset_state)
        self.real_start_warm = nimble._start_warm
        warm = mock.patch.object(nimble, "_start_warm")
        self.warm = warm.start()
        self.addCleanup(warm.stop)
        for name in self.ENV:
            os.environ.pop(name, None)
        os.environ["NIMBLE_RERANK_URL"] = self.BASE_URL

    def tearDown(self):
        for name in self.ENV:
            os.environ.pop(name, None)

    def test_invalid_numeric_settings_disable_rerank(self):
        for name in ("NIMBLE_RERANK_TIMEOUT", "NIMBLE_RERANK_MAX_CANDIDATES"):
            for bad in ("nope", ""):
                with self.subTest(name=name, value=bad):
                    os.environ[name] = bad
                    self.assertIsNone(nimble.settings())
                    before = copy.deepcopy(ROWS)
                    with mock.patch.object(
                        nimble, "_score", side_effect=AssertionError("should not score")
                    ):
                        self.assertEqual(nimble.rerank("zeta", ROWS), before)
            os.environ.pop(name, None)
        self.assertEqual(nimble.settings(), (self.ENDPOINT, 3.0, 10))

    def test_status_reports_disabled_skipped_and_reset(self):
        nimble.reset_status()
        self.assertIsNone(nimble.last_status())
        os.environ["NIMBLE_RERANK_URL"] = ""
        nimble.rerank("zeta", ROWS)
        self.assertEqual(nimble.last_status(), {"status": "disabled", "candidates": 0})
        os.environ["NIMBLE_RERANK_URL"] = self.BASE_URL
        nimble.rerank("zeta", ROWS[:1])
        self.assertEqual(nimble.last_status(), {"status": "skipped", "candidates": 1})

    def test_status_is_thread_local(self):
        with mock.patch.object(nimble, "_score", return_value=0.5):
            nimble.rerank("zeta", ROWS)
        seen = []
        worker = Thread(target=lambda: seen.append(nimble.last_status()))
        worker.start()
        worker.join()
        self.assertEqual(seen, [None])
        self.assertEqual(nimble.last_status()["status"], "applied")

    def test_timeout_is_capped_below_caller_deadline(self):
        os.environ["NIMBLE_RERANK_TIMEOUT"] = "60"
        self.assertEqual(nimble.settings()[1], 4.0)

    def test_failure_starts_cooldown_and_single_warmup(self):
        with mock.patch.object(nimble, "_score", side_effect=OSError("down")) as score:
            self.assertEqual(nimble.rerank("zeta", ROWS), ROWS)
            self.assertEqual(nimble.rerank("zeta", ROWS), ROWS)
            self.assertEqual(score.call_count, 1)
        self.assertEqual(self.warm.call_count, 1)
        nimble._skip_until = 0.0
        with mock.patch.object(nimble, "_score", side_effect=OSError("down")):
            nimble.rerank("zeta", ROWS)
        self.assertEqual(self.warm.call_count, 1)

    def test_fail_fast_clears_warming_when_thread_creation_fails(self):
        self.warm.side_effect = RuntimeError("cannot start thread")
        nimble._fail_fast(self.ENDPOINT, "zeta", ROWS)
        self.assertFalse(nimble._warming)
        self.assertGreater(nimble._skip_until, time.monotonic())

    def test_warm_success_clears_cooldown(self):
        nimble._skip_until, nimble._warming = 123.0, True
        with mock.patch.object(nimble, "_score", return_value=0.5) as score:
            nimble._warm(self.ENDPOINT, "zeta", "alpha")
        score.assert_called_once_with(self.ENDPOINT, nimble.WARMUP_TIMEOUT, "zeta", "alpha")
        self.assertEqual(nimble._skip_until, 0.0)
        self.assertFalse(nimble._warming)

    def test_warm_failure_is_best_effort(self):
        nimble._warming = True
        with mock.patch.object(nimble, "_score", side_effect=OSError("down")):
            nimble._warm(self.ENDPOINT, "zeta", "alpha")
        self.assertFalse(nimble._warming)

    def test_start_warm_spawns_daemon_thread(self):
        with mock.patch.object(nimble.threading, "Thread") as thread:
            self.real_start_warm(self.ENDPOINT, "zeta", "alpha")
        thread.assert_called_once_with(
            target=nimble._warm,
            args=(self.ENDPOINT, "zeta", "alpha"),
            daemon=True,
        )
        thread.return_value.start.assert_called_once_with()

    def test_cooldown_invalid_and_nonfinite_values_use_default(self):
        for value in ("nope", "", "inf", "-inf", "nan"):
            with self.subTest(value=value):
                os.environ["NIMBLE_RERANK_COOLDOWN"] = value
                self.assertEqual(nimble._cooldown(), nimble.DEFAULT_COOLDOWN)

    def test_cooldown_is_clamped(self):
        os.environ["NIMBLE_RERANK_COOLDOWN"] = "1"
        self.assertEqual(nimble._cooldown(), nimble.MIN_COOLDOWN)
        os.environ["NIMBLE_RERANK_COOLDOWN"] = "9999"
        self.assertEqual(nimble._cooldown(), nimble.MAX_COOLDOWN)

    def _sent_keep_alive(self, warm=False):
        probabilities = {"relevant": 0.9, "not_relevant": 0.1}
        answer = {"type": "choice", "choice": "relevant", "probabilities": probabilities}
        ok = json.dumps({"answers": {"relevance": answer}}).encode()
        with mock.patch.object(
            nimble.urllib.request, "urlopen", return_value=FakeResponse(body=ok)
        ) as urlopen:
            if warm:
                nimble._warm(self.ENDPOINT, "q", "t")
            else:
                nimble._score(self.ENDPOINT, 1.0, "q", "t")
        self.assertEqual(urlopen.call_args.args[0].full_url, self.ENDPOINT)
        return json.loads(urlopen.call_args.args[0].data)["keep_alive"]

    def test_keep_alive_defaults_to_keep_loaded(self):
        self.assertEqual(self._sent_keep_alive(), "-1m")

    def test_keep_alive_env_override(self):
        os.environ["NIMBLE_RERANK_KEEP_ALIVE"] = "10m"
        self.assertEqual(self._sent_keep_alive(), "10m")

    def test_keep_alive_blank_uses_default_and_warns(self):
        for value in ("", "  ", "\t"):
            with self.subTest(value=value):
                os.environ["NIMBLE_RERANK_KEEP_ALIVE"] = value
                with self.assertLogs(nimble.logger, level="WARNING") as logs:
                    self.assertEqual(self._sent_keep_alive(), "-1m")
                self.assertIn("Empty NIMBLE_RERANK_KEEP_ALIVE", logs.output[0])

    def test_keep_alive_bare_integers_are_seconds_and_warn(self):
        for value in ("-1", "0", "60", "+60", " 120 "):
            with self.subTest(value=value):
                os.environ["NIMBLE_RERANK_KEEP_ALIVE"] = value
                with self.assertLogs(nimble.logger, level="WARNING") as logs:
                    self.assertEqual(self._sent_keep_alive(), value.strip() + "s")
                self.assertIn("interpreting as seconds", logs.output[0])

    def test_warm_sends_configured_keep_alive(self):
        os.environ["NIMBLE_RERANK_KEEP_ALIVE"] = "10m"
        self.assertEqual(self._sent_keep_alive(warm=True), "10m")

    def test_rerank_service_and_legacy_hosts_are_allowed(self):
        for host in ("ollama-rerank", "ollama-coder", "localhost"):
            with self.subTest(host=host):
                base = f"http://{host}:11434"
                os.environ["NIMBLE_RERANK_URL"] = base
                self.assertEqual(nimble.settings(), (base + "/v1/systemone", 3.0, 10))

    def test_score_rejects_non_200_status(self):
        with (
            mock.patch.object(
                nimble.urllib.request, "urlopen", return_value=FakeResponse(status=201)
            ),
            self.assertRaises(nimble.RerankError) as raised,
        ):
            nimble._score(self.ENDPOINT, 1.0, "q", "t")
        self.assertEqual(str(raised.exception), "bad systemone status")

    def test_score_rejects_oversized_response(self):
        body = b"x" * (nimble.MAX_RESPONSE_BYTES + 1)
        with (
            mock.patch.object(
                nimble.urllib.request, "urlopen", return_value=FakeResponse(body=body)
            ),
            self.assertRaises(nimble.RerankError) as raised,
        ):
            nimble._score(self.ENDPOINT, 1.0, "q", "t")
        self.assertEqual(str(raised.exception), "systemone response too large")

    def test_all_exact_results_never_call_nimble(self):
        exact_only = [
            dict(ROWS[1], id="b1", path="b1.md"),
            dict(ROWS[1], id="b2", path="b2.md"),
        ]
        before = copy.deepcopy(exact_only)
        with mock.patch.object(nimble, "_score", side_effect=AssertionError("should not score")):
            self.assertEqual(nimble.rerank("zeta", exact_only), before)

    def test_expired_budget_returns_baseline_without_scoring(self):
        candidates = [dict(ROWS[0]), dict(ROWS[2])]
        before = copy.deepcopy(candidates)
        with mock.patch.object(nimble, "settings", return_value=(self.ENDPOINT, 0.0, 10)):
            with mock.patch.object(
                nimble, "_score", side_effect=AssertionError("should not score")
            ):
                self.assertEqual(nimble.rerank("zeta", candidates), before)

    def _many(self, n):
        return [dict(ROWS[0], id=f"r{i}", text=f"t{i}", path=f"r{i}.md") for i in range(n)]

    def test_candidate_cap_defaults_to_ten_and_opts_in_up_to_fifty(self):
        self.assertEqual(nimble.settings()[2], 10)
        for value, expected in (("30", 30), ("50", 50), ("99", 50), ("0", 1)):
            with self.subTest(value=value):
                os.environ["NIMBLE_RERANK_MAX_CANDIDATES"] = value
                self.assertEqual(nimble.settings()[2], expected)

    def test_concurrency_defaults_to_sequential_and_is_clamped(self):
        self.assertEqual(nimble.concurrency(), 1)
        for value, expected in (("4", 4), ("16", 4), ("0", 1), ("nope", 1)):
            with self.subTest(value=value):
                os.environ["NIMBLE_RERANK_CONCURRENCY"] = value
                self.assertEqual(nimble.concurrency(), expected)

    def test_parallel_scoring_keeps_order_and_bounds_workers(self):
        os.environ["NIMBLE_RERANK_CONCURRENCY"] = "4"
        os.environ["NIMBLE_RERANK_MAX_CANDIDATES"] = "30"
        rows = self._many(30)
        active, peak, lock = [0], [0], nimble.threading.Lock()

        def score(endpoint, timeout, query, text):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            with lock:
                active[0] -= 1
            return int(text[1:]) / 100  # Higher index scores higher.

        with mock.patch.object(nimble, "_score", side_effect=score) as scored:
            reranked = nimble.rerank("zeta", rows)
        self.assertEqual(scored.call_count, 30)
        self.assertEqual([r["id"] for r in reranked], [f"r{i}" for i in reversed(range(30))])
        self.assertLessEqual(peak[0], 4)
        self.assertGreater(peak[0], 1)

    def test_parallel_failure_or_deadline_returns_baseline(self):
        os.environ["NIMBLE_RERANK_CONCURRENCY"] = "4"
        os.environ["NIMBLE_RERANK_TIMEOUT"] = "0.2"
        rows = self._many(8)
        before = copy.deepcopy(rows)

        def failing(endpoint, timeout, query, text):
            if text == "t5":
                raise OSError("down")
            return 0.5

        def slow(endpoint, timeout, query, text):
            time.sleep(0.5 if text == "t3" else 0)
            return 0.5

        for side_effect in (failing, slow):
            with self.subTest(case=side_effect.__name__):
                nimble._reset_state()
                started = time.monotonic()
                with mock.patch.object(nimble, "_score", side_effect=side_effect):
                    self.assertEqual(nimble.rerank("zeta", rows), before)
                self.assertLess(time.monotonic() - started, 0.45)
                self.assertGreater(nimble._skip_until, time.monotonic())
                expected = "error" if side_effect is failing else "deadline"
                self.assertEqual(nimble.last_status()["status"], "failed")
                self.assertEqual(nimble.last_status()["reason"], expected)

    def test_passage_cap_default_and_bounds(self):
        self.assertEqual(nimble.max_passage_chars(), 4_000)
        for value, expected in (
            ("2500", 2500),
            ("10", nimble.MIN_PASSAGE_CHARS),
            ("99999", nimble.MAX_PASSAGE_CHARS),
            ("nope", nimble.DEFAULT_PASSAGE_CHARS),
            ("", nimble.DEFAULT_PASSAGE_CHARS),
        ):
            with self.subTest(value=value):
                os.environ["NIMBLE_RERANK_MAX_PASSAGE_CHARS"] = value
                self.assertEqual(nimble.max_passage_chars(), expected)

    def test_clip_prefers_whitespace_boundary(self):
        self.assertEqual(nimble._clip("short text", 100), "short text")
        self.assertEqual(nimble._clip("alpha bravo charlie", 13), "alpha bravo")
        self.assertEqual(nimble._clip("alpha\nbravo charlie", 9), "alpha")
        # No whitespace in the second half: hard cut at the limit.
        self.assertEqual(nimble._clip("ab " + "x" * 20, 10), "ab " + "x" * 7)
        self.assertEqual(nimble._clip("x" * 20, 10), "x" * 10)

    def _sent_state(self, query, text):
        ok = json.dumps(
            {
                "answers": {
                    "relevance": {
                        "type": "choice",
                        "choice": "relevant",
                        "probabilities": {"relevant": 0.9, "not_relevant": 0.1},
                    }
                }
            }
        ).encode()
        with mock.patch.object(
            nimble.urllib.request, "urlopen", return_value=FakeResponse(body=ok)
        ) as urlopen:
            nimble._score(self.ENDPOINT, 1.0, query, text)
        return json.loads(urlopen.call_args.args[0].data)["state"]

    def test_score_caps_query_and_passage(self):
        os.environ["NIMBLE_RERANK_MAX_PASSAGE_CHARS"] = "1000"
        state = self._sent_state("q" * 5000, "word " * 1000)
        query, candidate = state.split("\n\nCandidate:\n")
        self.assertEqual(len(query), len("Query:\n") + nimble.MAX_QUERY_CHARS)
        self.assertLessEqual(len(candidate), 1000)
        self.assertTrue(candidate.endswith("word"))

    @staticmethod
    def _http_error(code):
        return nimble.urllib.error.HTTPError("http://x", code, "err", {}, None)

    def test_single_overflow_retries_at_half_length(self):
        rows = [dict(ROWS[0], id=f"r{i}", text=f"t{i} " + "y " * 3000) for i in range(3)]
        sent = []

        def score(endpoint, timeout, query, text):
            sent.append((text[:2], len(text)))
            if text.startswith("t1") and len(text) > 2000:
                raise self._http_error(400)
            return {"t0": 0.1, "t1": 0.9, "t2": 0.5}[text[:2]]

        with mock.patch.object(nimble, "_score", side_effect=score):
            reranked = nimble.rerank("zeta", rows)
        self.assertEqual([r["id"] for r in reranked], ["r1", "r2", "r0"])
        retried = [length for key, length in sent if key == "t1"]
        self.assertEqual(len(retried), 2)
        self.assertLessEqual(retried[1], nimble.DEFAULT_PASSAGE_CHARS // 2)
        self.assertEqual(self.warm.call_count, 0)

    def test_repeated_overflow_demotes_only_that_candidate(self):
        for workers in ("1", "4"):
            with self.subTest(concurrency=workers):
                os.environ["NIMBLE_RERANK_CONCURRENCY"] = workers
                rows = [dict(ROWS[0], id=f"r{i}", text=f"t{i} long text") for i in range(4)]
                calls = []

                def score(endpoint, timeout, query, text, calls=calls):
                    calls.append(text[:2])
                    if text[:2] in ("t0", "t2"):
                        raise self._http_error(400)
                    return {"t1": 0.2, "t3": 0.8}[text[:2]]

                with mock.patch.object(nimble, "_score", side_effect=score):
                    reranked = nimble.rerank("zeta", rows)
                self.assertEqual([r["id"] for r in reranked], ["r3", "r1", "r0", "r2"])
                self.assertEqual(calls.count("t0"), 2)
                self.assertEqual(calls.count("t2"), 2)
                self.assertEqual(nimble._skip_until, 0.0)

    def test_non_overflow_errors_still_return_baseline(self):
        for error in (
            self._http_error(500),
            self._http_error(404),
            TimeoutError("slow"),
            OSError("down"),
            nimble.RerankError("malformed systemone response"),
        ):
            with self.subTest(error=repr(error)):
                nimble._reset_state()
                rows = [dict(ROWS[0], id=f"r{i}", text=f"t{i}") for i in range(3)]
                before = copy.deepcopy(rows)

                def score(endpoint, timeout, query, text, error=error):
                    if text == "t1":
                        raise error
                    return 0.9 if text == "t2" else 0.1

                with mock.patch.object(nimble, "_score", side_effect=score) as scored:
                    self.assertEqual(nimble.rerank("zeta", rows), before)
                self.assertEqual([c.args[3] for c in scored.call_args_list].count("t1"), 1)
                self.assertGreater(nimble._skip_until, time.monotonic())

    def test_overflow_then_other_error_returns_baseline(self):
        rows = [dict(ROWS[0], id=f"r{i}", text=f"t{i}") for i in range(2)]
        before = copy.deepcopy(rows)
        errors = iter([self._http_error(400), OSError("down")])

        def score(endpoint, timeout, query, text):
            if text == "t0":
                raise next(errors)
            return 0.5

        with mock.patch.object(nimble, "_score", side_effect=score):
            self.assertEqual(nimble.rerank("zeta", rows), before)

    def test_overflow_then_retry_http_error_returns_baseline(self):
        rows = [dict(ROWS[0], id=f"r{i}", text=f"t{i} " + "z " * 500) for i in range(2)]
        before = copy.deepcopy(rows)
        errors = iter([self._http_error(400), self._http_error(500)])

        def score(endpoint, timeout, query, text):
            if text.startswith("t0"):
                raise next(errors)
            return 0.5

        with mock.patch.object(nimble, "_score", side_effect=score):
            self.assertEqual(nimble.rerank("zeta", rows), before)
        self.assertGreater(nimble._skip_until, time.monotonic())


if __name__ == "__main__":
    unittest.main()
