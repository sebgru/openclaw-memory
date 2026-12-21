"""Optional, default-off Nimble reranking. Local Ollama; all-or-nothing bar overflow demotion."""

import concurrent.futures
import ipaddress
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from . import rerank_policy

logger = logging.getLogger(__name__)

LOCAL_HOSTS = {"localhost", "ollama-coder", "ollama-rerank"}
MAX_RESPONSE_BYTES = 1_000_000
DEFAULT_PASSAGE_CHARS, MIN_PASSAGE_CHARS, MAX_PASSAGE_CHARS = 4_000, 1_000, 8_000
MAX_QUERY_CHARS = 1_000
# Scores below any valid probability; demoted candidates keep their fused order.
DEMOTED_SCORE = -1.0
MODEL = "nimble:9b"
# Must stay below the caller's request window so a cold reranker cannot break /unified/search.
MAX_DEADLINE = 4.0
DEFAULT_DEADLINE = 3.0
WARMUP_TIMEOUT = 60.0
DEFAULT_CANDIDATES, MAX_CANDIDATES = 10, 50
MAX_CONCURRENCY = 4
DEFAULT_COOLDOWN, MIN_COOLDOWN, MAX_COOLDOWN = 30.0, 5.0, 300.0
_state_lock = threading.Lock()
_skip_until = 0.0
_warming = False
# Per-request outcome of the last rerank() call on this thread (see last_status()).
_status = threading.local()


class RerankError(Exception):
    pass


def settings():
    """Return (endpoint, deadline, candidate cap) or None when disabled/invalid."""
    endpoint = os.getenv("NIMBLE_RERANK_URL", "").strip()
    if not endpoint:
        return None
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host in LOCAL_HOSTS
    if (
        parsed.scheme != "http"
        or not local
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        return None
    try:
        deadline = min(
            MAX_DEADLINE,
            max(0.05, float(os.getenv("NIMBLE_RERANK_TIMEOUT", str(DEFAULT_DEADLINE)))),
        )
        cap = min(
            MAX_CANDIDATES,
            max(1, int(os.getenv("NIMBLE_RERANK_MAX_CANDIDATES", str(DEFAULT_CANDIDATES)))),
        )
    except ValueError:
        return None
    return endpoint.rstrip("/") + "/v1/systemone", deadline, cap


def _probability(payload):
    answer = payload.get("answers", {}).get("relevance") if isinstance(payload, dict) else None
    probabilities = answer.get("probabilities") if isinstance(answer, dict) else None
    relevant = probabilities.get("relevant") if isinstance(probabilities, dict) else None
    not_relevant = probabilities.get("not_relevant") if isinstance(probabilities, dict) else None
    if (
        not isinstance(answer, dict)
        or answer.get("type") != "choice"
        or answer.get("choice") not in {"relevant", "not_relevant"}
        or isinstance(relevant, bool)
        or isinstance(not_relevant, bool)
        or not isinstance(relevant, (int, float))
        or not isinstance(not_relevant, (int, float))
        or not math.isfinite(relevant)
        or not math.isfinite(not_relevant)
        or not 0 <= relevant <= 1
        or not 0 <= not_relevant <= 1
    ):
        raise RerankError("malformed systemone choice result")
    return float(relevant)


def _keep_alive():
    value = os.getenv("NIMBLE_RERANK_KEEP_ALIVE")
    if value is None:
        return "-1m"
    value = value.strip()
    if not value:
        logger.warning("Empty NIMBLE_RERANK_KEEP_ALIVE; using -1m")
        return "-1m"
    if re.fullmatch(r"[+-]?[0-9]+", value):
        logger.warning("Unit-less NIMBLE_RERANK_KEEP_ALIVE; interpreting as seconds")
        return value + "s"
    return value


def max_passage_chars():
    """Per-candidate character cap keeping query, passage and prompt inside Nimble's context."""
    try:
        value = int(os.getenv("NIMBLE_RERANK_MAX_PASSAGE_CHARS", str(DEFAULT_PASSAGE_CHARS)))
    except ValueError:
        return DEFAULT_PASSAGE_CHARS
    return min(MAX_PASSAGE_CHARS, max(MIN_PASSAGE_CHARS, value))


def _clip(text, limit):
    """Cut to at most limit chars, at the last whitespace when it keeps at least half."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind("\t"))
    return cut[:boundary].rstrip() if boundary >= limit // 2 else cut


def _score(endpoint, timeout, query, text):
    query, text = _clip(query, MAX_QUERY_CHARS), _clip(text, max_passage_chars())
    body = json.dumps(
        {
            "model": MODEL,
            "state": f"Query:\n{query}\n\nCandidate:\n{text}",
            "questions": {
                "relevance": {
                    "type": "choice",
                    "instructions": "Judge whether this candidate is useful evidence for answering the query. Judge relevance only, not truth.",
                    "criteria": {
                        "relevant": "Directly answers the query or contains useful, specific evidence for it.",
                        "not_relevant": "Does not materially help answer the query.",
                    },
                }
            },
            "keep_alive": _keep_alive(),
        }
    ).encode()
    request = urllib.request.Request(
        endpoint, body, {"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        if response.status != 200:
            raise RerankError("bad systemone status")
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RerankError("systemone response too large")
    try:
        return _probability(json.loads(raw))
    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
        raise RerankError("malformed systemone response") from exc


def concurrency():
    """Parallel scoring requests per query; 1 (default) keeps sequential scoring."""
    try:
        value = int(os.getenv("NIMBLE_RERANK_CONCURRENCY", "1"))
    except ValueError:
        return 1
    return min(MAX_CONCURRENCY, max(1, value))


def _remaining(expires):
    remaining = expires - time.monotonic()
    if remaining <= 0:
        raise RerankError("total scoring deadline exceeded")
    return remaining


def _is_overflow(exc):
    return isinstance(exc, urllib.error.HTTPError) and exc.code == 400


def _score_candidate(endpoint, expires, query, text):
    """Score one candidate; a 400 (context overflow) retries once at half length, then demotes."""
    try:
        return _score(endpoint, _remaining(expires), query, text)
    except urllib.error.HTTPError as exc:
        if not _is_overflow(exc):
            raise
    shorter = _clip(text, min(len(text), max_passage_chars()) // 2)
    try:
        return _score(endpoint, _remaining(expires), query, shorter)
    except urllib.error.HTTPError as exc:
        if not _is_overflow(exc):
            raise
    logger.warning("Nimble rejected candidate after retry; demoting it")
    return DEMOTED_SCORE


def _score_all(endpoint, deadline, query, selected):
    """Score every selected candidate within one total deadline or raise."""
    expires = time.monotonic() + deadline
    texts = [str(item.get("text", "")) for item in selected]
    workers = concurrency()
    if workers == 1:
        return [_score_candidate(endpoint, expires, query, text) for text in texts]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        # Each request gets the remaining budget as socket timeout; the shared wait enforces the total.
        futures = [pool.submit(_score_candidate, endpoint, expires, query, text) for text in texts]
        done, pending = concurrent.futures.wait(
            futures, timeout=deadline, return_when=concurrent.futures.FIRST_EXCEPTION
        )
        for future in done:
            # A worker failure stops the wait early; report it rather than the deadline.
            error = future.exception()
            if error is not None:
                raise error
        if pending:
            raise RerankError("total scoring deadline exceeded")
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _reset_state():
    global _skip_until, _warming
    with _state_lock:
        _skip_until, _warming = 0.0, False


def _warm(endpoint, query, text):
    global _skip_until, _warming
    try:
        _score(endpoint, WARMUP_TIMEOUT, query, text)
        with _state_lock:
            _skip_until = 0.0
    except Exception:  # noqa: BLE001 - warm-up is best effort
        pass
    finally:
        with _state_lock:
            _warming = False


def _start_warm(endpoint, query, text):
    threading.Thread(target=_warm, args=(endpoint, query, text), daemon=True).start()


def _cooldown():
    try:
        value = float(os.getenv("NIMBLE_RERANK_COOLDOWN", str(DEFAULT_COOLDOWN)))
    except ValueError:
        return DEFAULT_COOLDOWN
    return min(MAX_COOLDOWN, max(MIN_COOLDOWN, value)) if math.isfinite(value) else DEFAULT_COOLDOWN


def _fail_fast(endpoint, query, selected):
    """Start a cooldown after a failure; at most one warm-up request runs at a time."""
    global _skip_until, _warming
    with _state_lock:
        _skip_until = time.monotonic() + _cooldown()
        start = not _warming
        _warming = True
    if start:
        try:
            _start_warm(endpoint, query, str(selected[0].get("text", "")))
        except Exception:  # noqa: BLE001 - thread creation must not break search
            with _state_lock:
                _warming = False


def last_status():
    """Outcome of this thread's last rerank() call, or None if it never ran or was reset."""
    return getattr(_status, "value", None)


def reset_status():
    _status.value = None


def _record(status, candidates=0, started=None, reason=None):
    value = {"status": status, "candidates": candidates}
    if started is not None:
        value["ms"] = round((time.monotonic() - started) * 1000)
    if reason:
        value["reason"] = reason
    _status.value = value


def _is_deadline(exc):
    if isinstance(exc, TimeoutError) or "deadline" in str(exc):
        return True
    return isinstance(getattr(exc, "reason", None), TimeoutError)


def _pinned_exact():
    """Exact rows bypass Nimble; ``NIMBLE_RERANK_EXACT_TRANSCRIPTS`` reranks transcript ones.

    A verbatim query match inside a chat transcript is usually an earlier echo of the same
    question, not its answer, so it competes in the reranked pool like any other row.
    ``RERANK_TRANSCRIPT_ECHO_GUARD`` (default on) implies the same for transcript rows.
    """
    raw = os.getenv("NIMBLE_RERANK_EXACT_TRANSCRIPTS", "").strip().lower()
    if raw not in {"1", "true", "yes", "on"} and not rerank_policy.echo_guard_enabled():
        return lambda item: bool(item.get("exact_match"))
    return lambda item: (
        bool(item.get("exact_match"))
        and item.get("source")
        not in {
            "archive",
            "session",
        }
    )


def rerank(query, results):
    """Reorder bounded non-exact candidates; any failure returns baseline intact."""
    config = settings()
    if config is None:
        _record("disabled")
        return results
    if len(results) < 2:
        _record("skipped", len(results))
        return results
    endpoint, deadline, cap = config
    baseline = list(results)
    pinned = _pinned_exact()
    exact = [item for item in baseline if pinned(item)]
    selected = [item for item in baseline if not pinned(item)][:cap]
    selected_ids = {id(item) for item in selected}
    remaining_non_exact = [
        item for item in baseline if not pinned(item) and id(item) not in selected_ids
    ]
    if not selected:
        _record("skipped")
        return baseline
    if len(selected) < 2:
        _record("skipped", len(selected))
        return exact + selected + remaining_non_exact
    if time.monotonic() < _skip_until:
        _record("cooldown", len(selected))
        return baseline
    started = time.monotonic()
    try:
        scores = _score_all(endpoint, deadline, query, selected)
    except Exception as exc:  # noqa: BLE001 - no partial ordering may escape
        reason = "deadline" if _is_deadline(exc) else "error"
        _record("failed", len(selected), started, reason)
        logger.warning(
            "Nimble rerank failed (%s, %s) after %d ms; returning baseline and cooling down",
            reason,
            type(exc).__name__,
            _status.value["ms"],
        )
        _fail_fast(endpoint, query, selected)
        return baseline

    _record("applied", len(selected), started)
    selected_sorted = rerank_policy.order(selected, scores)
    return exact + selected_sorted + remaining_non_exact
