"""File-name (title) matching for named-document questions.

When a query names a document ("Verbraucherdarlehen", "birth certificate"), the file
name is a strong signal that plain chunk retrieval does not see: notes that merely
*mention* the document can outrank the document itself. ``promote`` lifts results whose
file name matches the query's content words to a bounded rank after reranking.

Everything is opt-in (``TITLE_PROMOTE``, default off) and dependency-free. Query
"concepts" are the content words of the query (stopwords dropped). An optional
translated query variant (any object with a ``translated`` list of ``"source->target
words"`` entries, e.g. a cross-lingual variant) adds translated spellings to the
matching concept; without a variant only the query's own words are used.
"""

from __future__ import annotations

import os
import re
import unicodedata

# Function words never used as concepts (German and English).
_STOPWORDS = frozenset(
    "der die das den dem des ein eine einen einem einer eines und oder aber ist sind war waren "
    "sein bin bist hat haben habe hatte wird werden wurde nicht kein keine ich du er sie es wir "
    "ihr mich mir dich dir uns euch mein meine meinen meinem meiner dein deine unser unsere "
    "mit von vom zu zum zur bei nach aus uber fur auf im in an am um durch gegen ohne bis seit "
    "als wie wo wann was wer wen wem warum welche welcher welches wieviel viel viele noch nur "
    "auch schon dann denn doch ja nein so sehr dass ob wenn gibt gab man etwas alle dies diese "
    "jetzt hier dort da gerade bitte "
    "the a an and or but is are was were be been am do does did have has had not no i you he "
    "she it we they me him her us them my your his its our their with of to for from on at by "
    "about as into over under than then that this these those there here what which who whom "
    "when where why how much many any some all each every can could would should will shall "
    "may might must please just also only still".split()
)

_TOKEN = re.compile(r"[\w][\w.'’-]*", re.UNICODE)
_SPLIT = re.compile(r"[^0-9a-z]+")
_MIN_TERM = 3
_PREFIX_MIN = 5

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def fold(text: str) -> str:
    """Casefold and strip diacritics (``ß`` -> ``ss``)."""
    text = text.casefold().replace("ß", "ss")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


_STOPWORDS_FOLDED = frozenset(fold(w) for w in _STOPWORDS)


def _flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def _int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def promote_enabled() -> bool:
    """``TITLE_PROMOTE``: lift file-name matches after rerank (default off)."""
    return _flag("TITLE_PROMOTE")


def compound_enabled() -> bool:
    """``TITLE_COMPOUND``: also match inside German compounds (default off)."""
    return _flag("TITLE_COMPOUND")


def _tokens(query: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN.findall(query):
        raw = raw.strip(".'’-")
        if raw[-2:].casefold() in {"'s", "’s"}:
            raw = raw[:-2]
        out.extend(part for part in raw.split("-") if part)
    return out


def concepts(query: str, variant=None) -> list[set[str]]:
    """One spelling set per content word: the word itself plus any translations."""
    translated: dict[str, set[str]] = {}
    if variant is not None:
        for entry in getattr(variant, "translated", ()):
            source, _, target = entry.rpartition("->")
            if source.split():
                translated.setdefault(fold(source.split()[-1]), set()).update(
                    fold(w) for w in target.split()
                )
    out: list[set[str]] = []
    seen: set[str] = set()
    for token in _tokens(query):
        key = fold(token)
        if len(key) < _MIN_TERM or key in _STOPWORDS_FOLDED or key in seen:
            continue
        seen.add(key)
        out.append({key} | translated.get(key, set()))
    return out


def _path_tokens(path: str) -> tuple[set[str], set[str]]:
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    parent = path.rsplit("/", 1)[0] if "/" in path else ""
    name = {t for t in _SPLIT.split(fold(stem)) if t}
    folder = {t for t in _SPLIT.split(fold(parent)) if t}
    return name, folder


def _hit(spellings: set[str], tokens: set[str]) -> bool:
    """True when a spelling equals, prefixes (5+ chars) or (compound mode) occurs in a token."""
    compound = compound_enabled()
    for spelling in spellings:
        for token in tokens:
            if token == spelling:
                return True
            if len(spelling) >= _PREFIX_MIN:
                if token.startswith(spelling):
                    return True
                # German compounds ("Privatleasing", "Verbraucherdarlehen").
                if compound and spelling in token:
                    return True
    return False


def match_score(path: str, wanted: list[set[str]]) -> tuple[int, int]:
    """(concepts matched in the file name, concepts matched anywhere in the path)."""
    name, folder = _path_tokens(path)
    in_name = sum(1 for spellings in wanted if _hit(spellings, name))
    anywhere = sum(1 for spellings in wanted if _hit(spellings, name | folder))
    return in_name, anywhere


def _needed(wanted: list[set[str]]) -> int:
    if len(wanted) <= 1:
        return 1
    return min(len(wanted), 2)


def is_title_match(path: str, wanted: list[set[str]]) -> bool:
    """A file-name match: at least one concept in the file name and enough across the path.

    One-word queries need that word in the file name; longer queries need two concepts
    in the path (a single generic word must not promote a file).
    """
    if not wanted:
        return False
    in_name, anywhere = match_score(path, wanted)
    return in_name >= 1 and anywhere >= _needed(wanted)


def promote(
    rows: list[dict], wanted: list[set[str]], slot: int = 3, scan: int = 30, max_moves: int = 2
) -> list[dict]:
    """Lift file-name matches from the top ``scan`` to at most rank ``slot`` (bounded).

    Rows already inside the top ``slot`` stay; at most ``max_moves`` rows move, to
    consecutive slots starting at ``slot``. Env overrides: ``TITLE_PROMOTE_RANK``,
    ``TITLE_PROMOTE_MAX``, ``TITLE_PROMOTE_SCAN``.
    """
    if not wanted:
        return rows
    slot = max(1, _int("TITLE_PROMOTE_RANK", slot))
    max_moves = _int("TITLE_PROMOTE_MAX", max_moves)
    scan = _int("TITLE_PROMOTE_SCAN", scan)
    rows = list(rows)
    movers = []
    for index, row in enumerate(rows[:scan]):
        if index < slot:
            continue
        path = str(row.get("path", ""))
        if is_title_match(path, wanted):
            movers.append((-match_score(path, wanted)[1], index, row))
    movers.sort(key=lambda item: (item[0], item[1]))
    target = slot - 1
    for _, _, row in movers[:max_moves]:
        index = next(i for i, other in enumerate(rows) if other is row)
        rows.pop(index)
        rows.insert(min(target, len(rows)), row)
        debug = row.get("fusion_debug")
        if isinstance(debug, dict):
            debug["title_match"] = {"from_rank": index + 1, "to_rank": target + 1}
        target += 1
    return rows
