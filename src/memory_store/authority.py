"""Authoritative-source prior for personal-fact queries (opt-in, ``AUTHORITY_PRIOR``).

For a query that asks about the owner or family, the authoritative files are
the sources that count: the generic personal-fact files (``PERSONAL_FACT_PATHS``)
plus curated files and documents derived from the fact store. The prior works in two bounded steps around the fused Nimble rerank:

1. ``into_rerank_pool``: the best row of each authoritative file that sits
   below the rerank window is moved to the window's tail, so Nimble scores it
   instead of it being cut off by fused rank.
2. ``lift``: after rerank, the first ``AUTHORITY_PRIOR_MAX`` authoritative rows
   (one per file, in reranked order) move up to ``AUTHORITY_PRIOR_RANK``.
   Rows already at or above that rank stay where they are.

Person-specific authoritative files come from the fact store, never from
configuration: the ``curated_file`` (workspace-relative) and ``document``
(documents-root-relative) provenance and evidence refs of current,
owner-confirmed, non-restricted facts of one person (see
:func:`set_sources_provider`). The refs are ranking hints only; names are used only to match the query, and no fact value
is surfaced. A query that names exactly one linked person (owner, spouse or
child, by a name token no other linked person shares; the owner only without a
family word) uses that person's files. A first-person query without a family
word or name (``my place of birth``) uses the owner's. Anything else uses none,
so a question about a family member never lifts the owner's files. A
document missing from the documents lane is fetched by one path-restricted
lexical pass as a below-floor candidate.

With the flag off nothing here runs.
"""

import os
import threading
import time
from collections.abc import Callable

from . import crosslingual

_TRUE = {"1", "true", "yes", "on"}


def _flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE


def _int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def enabled() -> bool:
    return _flag("AUTHORITY_PRIOR")


# Fact-derived sources:
# [{"subject": str, "names": [str], "documents": [str], "curated": [str]}].
SourcesProvider = Callable[[], list[dict]]
_TTL = 300.0
_provider: SourcesProvider | None = None
_cache: list[dict] = []
_expires = 0.0
_lock = threading.Lock()


def set_sources_provider(provider: SourcesProvider | None) -> None:
    """Inject the fact-store source of authoritative files and reset the cache."""
    global _provider
    with _lock:
        _provider = provider
    invalidate()


def invalidate() -> None:
    """Drop cached sources (call after a fact write)."""
    global _expires, _cache
    with _lock:
        _cache, _expires = [], 0.0


def sources() -> list[dict]:
    """Fact-derived sources, cached for five minutes; a failing provider yields none."""
    global _expires, _cache
    with _lock:
        if _provider is None:
            return []
        now = time.monotonic()
        if now >= _expires:
            try:
                _cache = [
                    {
                        "subject": str(item["subject"]),
                        "names": [str(name) for name in item.get("names", [])],
                        "documents": list(dict.fromkeys(str(d) for d in item["documents"])),
                        "curated": list(dict.fromkeys(str(c) for c in item.get("curated", []))),
                    }
                    for item in _provider()
                ]
            except Exception:
                _cache = []
            _expires = now + _TTL
        return _cache


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in (crosslingual.fold(t).strip(".'’-") for t in crosslingual._TOKEN.findall(text))
        if len(token) > 1
    }


def target_subject(query: str, sources_: list[dict]) -> str | None:
    """The one person a query is about, for document lookup, or ``None``."""
    words = {w[:-2] if w.endswith(("'s", "’s")) else w for w in _tokens(query)}
    names = {item["subject"]: set().union(*map(_tokens, item["names"])) for item in sources_}
    named = []
    for subject, tokens in names.items():
        others = set().union(*(t for s, t in names.items() if s != subject))
        if words & (tokens - others):
            named.append(subject)
    if len(named) == 1:
        # "<owner>'s wife": the owner's name plus a family word is about someone else.
        if named[0] == "person:owner" and words & crosslingual._FAMILY:
            return None
        return named[0]
    if named:
        return None
    return "person:owner" if crosslingual.owner_targeted(query) else None


def _targeted(query: str) -> dict:
    sources_ = sources()
    subject = target_subject(query, sources_)
    return next((item for item in sources_ if item["subject"] == subject), {})


def document_paths(query: str) -> list[str]:
    """Authoritative documents of the person the query is about (fact-derived)."""
    return list(_targeted(query).get("documents", []))


def curated_paths(query: str) -> list[str]:
    """Curated workspace files of the person the query is about (fact-derived)."""
    return list(_targeted(query).get("curated", []))


def settings(query: str, personal: dict | None) -> dict | None:
    """Authority settings for a detected personal query, or ``None`` when inactive."""
    if not enabled() or personal is None:
        return None
    target = _targeted(query)
    docs = list(target.get("documents", []))
    paths = list(dict.fromkeys([*personal["paths"], *target.get("curated", []), *docs]))
    if not paths:
        return None
    return {
        "paths": paths,
        "curated_paths": list(target.get("curated", [])),
        "doc_paths": docs,
        "rank": _int("AUTHORITY_PRIOR_RANK", 1),
        "max": _int("AUTHORITY_PRIOR_MAX", 1),
        "pool": _int("AUTHORITY_PRIOR_POOL", 5) if _flag("AUTHORITY_RERANK_POOL", True) else 0,
    }


def _best_per_file(rows: list[dict], paths: list[str], limit: int) -> list[int]:
    """Indices of the first row of each authoritative file, in row order."""
    wanted = set(paths)
    seen: set[str] = set()
    picked: list[int] = []
    for index, row in enumerate(rows):
        path = str(row.get("path", ""))
        if path in wanted and path not in seen:
            seen.add(path)
            picked.append(index)
            if len(picked) >= limit:
                break
    return picked


def into_rerank_pool(rows: list[dict], settings_: dict, window: int) -> list[dict]:
    """Move authoritative rows below ``window`` to the window's tail (bounded by ``pool``)."""
    if not settings_ or not settings_["pool"] or window < 2:
        return rows
    picked = _best_per_file(rows, settings_["paths"], settings_["pool"])
    outside = [i for i in picked if i >= window]
    if not outside:
        return rows
    # Never fill more than half the window with pulled-in rows.
    outside = outside[: max(1, window // 2)]
    moved = [rows[i] for i in outside]
    for row in moved:
        row.setdefault("fusion_debug", {})["authority_pool_from"] = rows.index(row) + 1
    keep = [row for i, row in enumerate(rows) if i not in set(outside)]
    at = window - len(moved)
    return keep[:at] + moved + keep[at:]


def lift(rows: list[dict], settings_: dict) -> list[dict]:
    """Lift the first ``max`` authoritative rows (one per file) to ``rank``."""
    if not settings_:
        return rows
    target = settings_["rank"] - 1
    picked = _best_per_file(rows, settings_["paths"], settings_["max"])
    movers = [i for i in picked if i > target]
    if not movers:
        return rows
    stay = [i for i in picked if i <= target]
    # Already-high authoritative rows keep their slot; the rest follow them.
    slot = max([target] + [i + 1 for i in stay])
    mover_set = set(movers)
    lifted = [rows[i] for i in movers]
    rest = [row for i, row in enumerate(rows) if i not in mover_set]
    for row, new_index in zip(lifted, range(slot, slot + len(lifted)), strict=True):
        row.setdefault("fusion_debug", {})["authority_prior"] = {
            "from_rank": rows.index(row) + 1,
            "to_rank": new_index + 1,
        }
    return rest[:slot] + lifted + rest[slot:]
