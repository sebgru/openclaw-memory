import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import fixture_harness as fh  # noqa: E402

SRC = Path(__file__).parents[1] / "src"


class FixtureHarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.svc.close() if hasattr(self, "svc") else None
        self.tmp.cleanup()

    def boot(self, **kwargs):
        self.svc = fh.ScratchService(
            SRC,
            self.dir,
            main_db=str(self.dir / "m.db"),
            archive_db=str(self.dir / "a.db"),
            documents_db=str(self.dir / "d.db"),
            **kwargs,
        )
        return self.svc

    def test_seeded_files_are_searchable_in_every_lane(self):
        svc = self.boot()
        stores = svc.stores()
        fh.seed_markdown(stores["main"], "memory/2026-01-01.md", "# Note\n\nzorblax main marker")
        fh.seed_markdown(
            stores["archive"],
            "sessions/2026/2026-01/agent:main:dashboard:abc-1.md",
            fh.session_markdown(
                "agent:main:dashboard:abc", [("User", "2026-01-01 10:00", "quibrax archive marker")]
            ),
        )
        fh.seed_document(stores["documents"], "shared/doc.md", "# Doc\n\nvelmorix document marker")
        for query, path in (
            ("zorblax", "memory/2026-01-01.md"),
            ("quibrax", "sessions/2026/2026-01/agent:main:dashboard:abc-1.md"),
            ("velmorix", "shared/doc.md"),
        ):
            payload, _ = svc.search(query)
            self.assertIn(path, [r["path"] for r in payload["results"]], query)

    def test_mail_lane_needs_token_and_returns_seeded_mail(self):
        svc = fh.ScratchService(
            SRC, self.dir, main_db=str(self.dir / "m.db"), mail_db=str(self.dir / "mail.db")
        )
        self.svc = svc
        fh.seed_mail(
            svc.stores()["mail"],
            "mail/1.md",
            "# Scan\n\nflimbork scanned letter",
            subject="s",
            sender="x@example.invalid",
            date="2026-01-01",
        )
        payload, _ = svc.search("flimbork", scope="mail")
        self.assertEqual([r["path"] for r in payload["results"]], ["mail/1.md"])

    def test_paths_and_hosts_outside_scratch_are_refused(self):
        with self.assertRaises(fh.ScratchViolation):
            fh.ScratchService(SRC, self.dir, main_db="/tmp/not-scratch.db")
        with self.assertRaises(fh.ScratchViolation):
            fh.ScratchService(
                SRC, self.dir, main_db=str(self.dir / "m.db"), rerank_url="http://example.com"
            )
        with self.assertRaises(fh.ScratchViolation):
            fh.ScratchService(
                SRC, self.dir, main_db=str(self.dir / "m.db"), embedding_url="http://memory-live:1"
            )

    def test_source_failure_is_named_and_undone(self):
        svc = self.boot()
        fh.seed_document(svc.stores()["documents"], "shared/doc.md", "# Doc\n\nvelmorix")
        undo = fh.fail_source(svc.stores()["documents"])
        payload, _ = svc.search("velmorix")
        self.assertEqual(payload["coverage"]["documents"], "unavailable")
        self.assertTrue(any(w.startswith("documents:") for w in payload["warnings"]))
        undo()
        payload, _ = svc.search("velmorix")
        self.assertEqual(payload["coverage"]["documents"], "searched")

    def test_vector_backend_failure_reports_lexical_fallback(self):
        svc = self.boot()
        fh.seed_markdown(svc.stores()["main"], "memory/n.md", "# N\n\nzorblax")
        svc.server.vector_store = fh.RaisingVectorStore()
        payload, _ = svc.search("zorblax", scope="main")
        self.assertEqual(payload["degraded"], {"main": "lexical_fallback"})
        self.assertEqual(payload["results"][0]["path"], "memory/n.md")

    def test_dead_reranker_is_reported_failed(self):
        svc = self.boot(rerank_url=fh.dead_loopback_url(), env={"NIMBLE_RERANK_TIMEOUT": "1"})
        fh.seed_markdown(svc.stores()["main"], "memory/a.md", "# A\n\nzorblax alpha marker")
        fh.seed_markdown(svc.stores()["main"], "memory/b.md", "# B\n\nzorblax beta marker")
        payload, _ = svc.search("marker zorblax", scope="main")
        self.assertEqual(payload["rerank"]["status"], "failed")
        self.assertEqual(len(payload["results"]), 2)

    def test_cold_rerank_stub_blocks_only_first_request(self):
        stub = fh.ColdRerankStub(cold_seconds=0.3)
        try:
            svc = self.boot(
                rerank_url=stub.url,
                env={"NIMBLE_RERANK_TIMEOUT": "0.1", "NIMBLE_RERANK_COOLDOWN": "5"},
            )
            fh.seed_markdown(svc.stores()["main"], "memory/a.md", "# A\n\nzorblax alpha marker")
            fh.seed_markdown(svc.stores()["main"], "memory/b.md", "# B\n\nzorblax beta marker")
            payload, latency = svc.search("marker zorblax", scope="main")
            self.assertEqual(payload["rerank"]["status"], "failed")
            self.assertLess(latency, 2)
        finally:
            stub.close()


if __name__ == "__main__":
    unittest.main()
