"""Authoritative-source prior for personal-fact queries (opt-in, ``AUTHORITY_PRIOR``).

For a query that asks about the owner or family, the configured authoritative
files (the personal-fact files plus ``AUTHORITY_PRIOR_PATHS``) are the sources
that count. The prior works in two bounded steps around the fused Nimble rerank:

1. ``into_rerank_pool``: the best row of each authoritative file that sits
   below the rerank window is moved to the window's tail, so Nimble scores it
   instead of it being cut off by fused rank.
2. ``lift``: after rerank, the first ``AUTHORITY_PRIOR_MAX`` authoritative rows
   (one per file, in reranked order) move up to ``AUTHORITY_PRIOR_RANK``.
   Rows already at or above that rank stay where they are.

``AUTHORITY_DOC_PATHS`` names owner identity documents (for example a passport
scan). They count only for first-person queries without a family word or a
personal name (``my place of birth``), so a question about a family member never
lifts the owner's documents. If such a document is missing from the documents
lane, one path-restricted lexical pass fetches it as a below-floor candidate.

With the flag off nothing here runs.
"""

import os

from . import crosslingual

_TRUE = {"1", "true", "yes", "on"}


def _flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE


def _paths(name: str) -> list[str]:
    return [p.strip() for p in os.getenv(name, "").split(",") if p.strip()]


def _int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def enabled() -> bool:
    return _flag("AUTHORITY_PRIOR")


def settings(query: str, personal: dict | None) -> dict | None:
    """Authority settings for a detected personal query, or ``None`` when inactive."""
    if not enabled() or personal is None:
        return None
    paths = list(dict.fromkeys(personal["paths"] + _paths("AUTHORITY_PRIOR_PATHS")))
    docs = _paths("AUTHORITY_DOC_PATHS") if crosslingual.owner_targeted(query) else []
    paths += [p for p in docs if p not in paths]
    if not paths:
        return None
    return {
        "paths": paths,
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
