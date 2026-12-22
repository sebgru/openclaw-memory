"""Single-slot background job tracker for archive reindex runs.

``POST /archive/index`` can take many minutes on a large archive, longer than
callers' HTTP timeouts. The handler therefore starts the scan here and answers
``202`` immediately; ``GET /archive/status`` reports the current or last job.
Only one job runs at a time; the last finished job stays visible until replaced.
"""

import logging
import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .indexer import IndexBusyError

logger = logging.getLogger("memory_store.reindex_jobs")


def sanitize_error(exc: BaseException) -> str:
    """Short, caller-safe description: no paths, SQL, or exception payloads."""
    if isinstance(exc, IndexBusyError):
        return "index already running"
    if isinstance(exc, FileNotFoundError):
        return "archive root does not exist"
    if isinstance(exc, sqlite3.Error):
        return "database busy or unavailable"
    return f"reindex failed ({type(exc).__name__})"


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ReindexJobs:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._job) if self._job else None

    def start(self, run: Callable[[], dict[str, int]]) -> tuple[dict[str, Any], bool]:
        """Start ``run`` in a thread unless a job is running.

        Returns ``(job, started)``; when ``started`` is false, ``job`` is the
        job that is already running.
        """
        with self._lock:
            if self._job and self._job["status"] == "running":
                return dict(self._job), False
            job: dict[str, Any] = {
                "job_id": uuid.uuid4().hex,
                "status": "running",
                "started_at": _now(),
                "finished_at": None,
                "error": None,
                "counts": None,
            }
            self._job = job
            snapshot = dict(job)
        self._thread = threading.Thread(
            target=self._execute, args=(job, run), name="archive-reindex", daemon=True
        )
        self._thread.start()
        return snapshot, True

    def wait(self, timeout: float | None = 30) -> dict[str, Any] | None:
        """Block until the current job finishes (used by tests and shutdown)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.snapshot()

    def _execute(self, job: dict[str, Any], run: Callable[[], dict[str, int]]) -> None:
        try:
            counts = run()
            outcome: dict[str, Any] = {"status": "succeeded", "counts": counts}
        except Exception as exc:
            # Full detail stays in the server log; the status endpoint only
            # exposes the sanitized message.
            logger.warning("archive reindex %s failed: %s", job["job_id"], exc)
            outcome = {"status": "failed", "error": sanitize_error(exc)}
        with self._lock:
            job.update(outcome, finished_at=_now())
