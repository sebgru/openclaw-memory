"""Document dates for result provenance.

``date_kind`` tells the reader what the date means: ``document`` (stated in the
document or its path), ``modified`` (file modification time) or ``sent`` (mail).
When none is known the fields are left out.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

_ISO = re.compile(r"(?<!\d)(?:19|20)\d\d-\d\d-\d\d(?!\d)")


def _iso(value) -> str | None:
    text = str(value or "")[:10]
    try:
        return date.fromisoformat(text).isoformat() if _ISO.fullmatch(text) else None
    except ValueError:
        return None


def _path_date(path: str) -> str | None:
    """The last valid ISO date in the path: a file name beats its folders."""
    for candidate in reversed(_ISO.findall(path)):
        if found := _iso(candidate):
            return found
    return None


def _modified_date(path: str, root) -> str | None:
    if not root or not path:
        return None
    try:
        base = Path(root).resolve()
        target = (base / path).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return None
        return datetime.fromtimestamp(target.stat().st_mtime, UTC).date().isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def file_date(item: dict, root) -> dict:
    """``{"date", "date_kind"}`` for an indexed file row, or ``{}``."""
    path = str(item.get("path", ""))
    if found := _iso(item.get("doc_date")) or _path_date(path):
        return {"date": found, "date_kind": "document"}
    if found := _modified_date(path, root):
        return {"date": found, "date_kind": "modified"}
    return {}


def mail_date(value) -> dict:
    """``{"date", "date_kind"}`` for a mail ``Date`` value (ISO or RFC 2822), or ``{}``."""
    found = _iso(value)
    if not found:
        try:
            found = parsedate_to_datetime(str(value)).date().isoformat()
        except (TypeError, ValueError, IndexError, OverflowError):
            return {}
    return {"date": found, "date_kind": "sent"}
