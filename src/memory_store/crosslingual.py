"""Cross-lingual (DE<->EN) query variants and personal-fact query detection.

The default path is deterministic and dependency-free: a curated lexicon plus
greedy German compound splitting. An optional LLM path (``CROSSLINGUAL_LLM=on``)
reuses the bounded local translation client from :mod:`mail_dual` and falls
back to the lexicon on any failure or timeout.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from .fusion import RRF_K
from .lexicon_de_en import ENTRIES

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

# Function words never carried into a variant; they only help language detection.
STOPWORDS_DE = frozenset(
    "der die das den dem des ein eine einen einem einer eines und oder aber ist sind war waren "
    "sein bin bist hat haben habe hatte wird werden wurde nicht kein keine ich du er sie es wir "
    "ihr mich mir dich dir uns euch mein meine meinen meinem meiner meines dein deine deinen "
    "deinem deiner unser unsere unseren unserem unserer euer eure ihre ihren ihrem ihrer sein "
    "seine seinen seinem seiner mit von vom zu zum zur bei nach aus über fuer für auf im in an "
    "am ans um durch gegen ohne bis seit als wie wo wann was wer wen wem warum wieso weshalb "
    "welche welcher welches welchen wieviel viel viele noch nur auch schon dann denn doch ja "
    "nein so sehr dass ob wenn gibt gab man etwas alle aller alles dies diese dieser dieses "
    "diesen jetzt hier dort da gerade bitte".split()
)
STOPWORDS_EN = frozenset(
    "the a an and or but is are was were be been being am do does did done have has had having "
    "not no i you he she it we they me him her us them my mine your yours his its our ours "
    "their theirs with of to for from on in at by about as into over under than then so very "
    "that this these those there here what which who whom whose when where why how much many "
    "any some all each every can could would should will shall may might must at the moment "
    "please just also only still".split()
)
# Weak lexicon words that exist in both languages or carry no topic signal.
_AMBIGUOUS = frozenset(
    "dashboard test hotel server index team status baby hobby budget sensor insulin bank "
    "garage laptop ticket fonds leasing operation problem projekt project kurs".split()
)

_TOKEN = re.compile(r"[\w][\w.'’-]*", re.UNICODE)
_FUGEN = ("es", "en", "s", "n", "e")
_MIN_PART = 3
MIN_PREFIX_LENGTH = 5


def fold(text: str) -> str:
    """Casefold and strip diacritics (``ß`` -> ``ss``) for lexicon lookup."""
    text = text.casefold().replace("ß", "ss")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# Tokens are compared after ``fold``, so stopwords must be folded too ("für" -> "fur").
_STOPWORDS_DE_FOLDED = frozenset(fold(w) for w in STOPWORDS_DE)
_STOPWORDS_EN_FOLDED = frozenset(fold(w) for w in STOPWORDS_EN)
_STOPWORDS_FOLDED = _STOPWORDS_DE_FOLDED | _STOPWORDS_EN_FOLDED


def _parse_entries(entries: str):
    de2en: dict[str, list[str]] = {}
    en2de: dict[str, list[str]] = {}
    for raw in entries.splitlines():
        line = raw.split("#", 1)[0].strip()
        if "|" not in line:
            continue
        left, right = (side.strip() for side in line.split("|", 1))
        german = [w.strip() for w in left.split(",") if w.strip()]
        english = [w.strip() for w in right.split(",") if w.strip()]
        if not german or not english:
            continue
        emitted_en = english[:2]
        emitted_de = german[:2]
        for word in german:
            de2en.setdefault(fold(word), list(emitted_en))
        for word in english:
            targets = en2de.setdefault(fold(word), [])
            for target in emitted_de:
                if target not in targets and len(targets) < 3:
                    targets.append(target)
    return de2en, en2de


DE_TO_EN, EN_TO_DE = _parse_entries(ENTRIES)
_EN_PHRASE_MAX = max(len(key.split()) for key in EN_TO_DE)


def lexicon_size() -> int:
    return len(DE_TO_EN)


@lru_cache(maxsize=4096)
def split_compound(word: str) -> tuple[str, ...] | None:
    """Split a German compound into lexicon words (greedy longest match).

    Linking elements (Fugen ``-s-``, ``-es-``, ``-n-``, ``-en-``, ``-e-``) between
    parts are dropped. Returns ``None`` unless every part is a lexicon word, so
    unknown words are never mangled.
    """
    key = fold(word)
    if key in DE_TO_EN:
        return (key,)
    if len(key) < 2 * _MIN_PART:
        return None
    for end in range(len(key) - _MIN_PART, _MIN_PART - 1, -1):
        head = key[:end]
        if head not in DE_TO_EN:
            continue
        rest = key[end:]
        options = [rest] + [
            rest[len(f) :] for f in _FUGEN if rest.startswith(f) and len(rest) - len(f) >= _MIN_PART
        ]
        for option in options:
            tail = split_compound(option)
            if tail:
                return (head, *tail)
    return None


def _is_entity(token: str) -> bool:
    """Names, model IDs and numbers survive translation verbatim."""
    return (
        any(c.isdigit() for c in token)
        or any(c.isupper() for c in token[1:])
        or (len(token) > 1 and token.isupper())
    )


def _tokens(query: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN.findall(query):
        raw = raw.strip(".'’-")
        if raw[-2:].casefold() in {"'s", "’s"}:
            raw = raw[:-2]  # "wife's" -> "wife"
        if not raw:  # pragma: no cover - _TOKEN matches always start with a word character
            continue
        if "-" in raw:
            # "DeepSeek-Modell-ID": keep entity parts, translate the rest.
            out.extend(part for part in raw.split("-") if part)
        else:
            out.append(raw)
    return out


def detect_query_language(query: str) -> tuple[str | None, dict]:
    """Classify a short query as ``de``/``en`` only when one language clearly dominates."""
    de = en = 0
    for token in _tokens(query):
        key = fold(token)
        if _is_entity(token) or key in _AMBIGUOUS:
            continue
        in_de = key in _STOPWORDS_DE_FOLDED or key in DE_TO_EN
        in_en = key in _STOPWORDS_EN_FOLDED or key in EN_TO_DE
        if any(c in token.casefold() for c in "äöüß"):
            in_de, in_en = True, False
        elif not in_de and not in_en and split_compound(token):
            in_de = True
        if in_de and in_en:
            continue
        de += in_de
        en += in_en
    evidence = {"de": de, "en": en}
    if de > en and de >= 2 * en and de >= 1:
        return "de", evidence
    if en > de and en >= 2 * de and en >= 1:
        return "en", evidence
    return None, evidence


@dataclass
class QueryVariant:
    text: str
    source: str
    target: str
    method: str = "lexicon"
    terms: list[str] = field(default_factory=list)
    prefix_terms: list[str] = field(default_factory=list)
    translated: list[str] = field(default_factory=list)

    def debug(self) -> dict:
        return {
            "variant": self.text,
            "source_language": self.source,
            "target_language": self.target,
            "method": self.method,
            "translated_terms": self.translated,
            "prefix_terms": self.prefix_terms,
        }


def _translate_de(tokens: list[str]) -> tuple[list[str], list[str]]:
    terms: list[str] = []
    translated: list[str] = []
    for token in tokens:
        key = fold(token)
        if _is_entity(token):
            terms.append(token)
            continue
        if key in _STOPWORDS_FOLDED:
            continue
        parts = split_compound(token)
        if not parts:
            terms.append(token)
            continue
        out = []
        for part in parts:
            out.extend(DE_TO_EN[part][:1] if len(parts) > 1 else DE_TO_EN[part])
        terms.extend(out)
        translated.append(f"{token}->{' '.join(out)}")
    return terms, translated


def _translate_en(tokens: list[str]) -> tuple[list[str], list[str]]:
    terms: list[str] = []
    translated: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if _is_entity(token):
            terms.append(token)
            i += 1
            continue
        for width in range(min(_EN_PHRASE_MAX, len(tokens) - i), 0, -1):
            phrase = " ".join(fold(t) for t in tokens[i : i + width])
            if phrase in EN_TO_DE and (width > 1 or phrase not in _STOPWORDS_EN_FOLDED):
                out = EN_TO_DE[phrase]
                terms.extend(out)
                translated.append(f"{' '.join(tokens[i : i + width])}->{' '.join(out)}")
                i += width
                break
        else:
            if fold(token) not in _STOPWORDS_FOLDED:
                terms.append(token)
            i += 1
    return terms, translated


def lexicon_variant(query: str) -> QueryVariant | None:
    language, _ = detect_query_language(query)
    if language is None:
        return None
    tokens = _tokens(query)
    if language == "de":
        terms, translated = _translate_de(tokens)
    else:
        terms, translated = _translate_en(tokens)
    if not translated:
        return None
    unique: list[str] = []
    seen: set[str] = set()
    for term in terms:
        for word in term.split():
            if fold(word) not in seen:
                seen.add(fold(word))
                unique.append(word)
    original = {fold(t) for t in tokens}
    if not {fold(t) for t in unique} - original:
        return None
    target = "en" if language == "de" else "de"
    # English->German cannot build compounds ("lease" -> "Leasingvertrag"), so
    # German-target terms match as FTS prefixes when long enough to stay precise.
    # Only lexicon output is prefixed; kept original words stay exact.
    produced = {fold(w) for entry in translated for w in entry.rsplit("->", 1)[1].split()}
    prefix = (
        [
            t
            for t in unique
            if fold(t) in produced and len(t) >= MIN_PREFIX_LENGTH and not _is_entity(t)
        ]
        if target == "de"
        else []
    )
    return QueryVariant(
        text=" ".join(unique),
        source=language,
        target=target,
        terms=unique,
        prefix_terms=prefix,
        translated=translated,
    )


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def enabled() -> bool:
    return _flag("CROSSLINGUAL_QUERY", True)


def lanes() -> set[str]:
    raw = os.getenv("CROSSLINGUAL_LANES", "main,documents")
    return {lane.strip().lower() for lane in raw.split(",") if lane.strip()}


def lanes_for(variant: QueryVariant | None) -> set[str]:
    """Lanes that get the translated pass for ``variant``.

    An explicit ``CROSSLINGUAL_LANES`` always wins. Otherwise, with
    ``CROSSLINGUAL_DIRECTIONAL`` on (the default), the translated variant goes only to
    the lane whose content is in the target language: a German query translated to
    English searches the (mostly English) notes lane, an English query translated to
    German searches the (mostly German) documents lane. With the flag off, the static
    ``CROSSLINGUAL_LANES`` default (main,documents) applies.
    """
    if variant is None:
        return set()
    if os.getenv("CROSSLINGUAL_LANES", "").strip():
        return lanes()
    if directional():
        return {"main"} if variant.target == "en" else {"documents"}
    return lanes()


def directional() -> bool:
    return _flag("CROSSLINGUAL_DIRECTIONAL", True)


def weight() -> float:
    try:
        value = float(os.getenv("CROSSLINGUAL_WEIGHT", "1.0"))
    except ValueError:
        return 1.0
    return max(0.0, min(1.0, value))


def _llm_variant(query: str, fallback: QueryVariant | None) -> QueryVariant | None:
    from . import mail_dual

    config = mail_dual.settings(
        enabled_var="CROSSLINGUAL_LLM", prefix="CROSSLINGUAL_LLM", default_timeout=0.8
    )
    if config is None:
        return fallback
    try:
        text = mail_dual.translate_with(query, config, kind="personal notes search query")
    except Exception:
        text = None
    if not text:
        return fallback
    language, _ = detect_query_language(query)
    source = fallback.source if fallback else (language or "unknown")
    target = fallback.target if fallback else ("en" if source == "de" else "de")
    terms = [t for t in _tokens(text) if fold(t) not in _STOPWORDS_FOLDED]
    prefix = fallback.prefix_terms if fallback else []
    return QueryVariant(
        text=" ".join(terms),
        source=source,
        target=target,
        method="llm",
        terms=terms,
        prefix_terms=prefix,
        translated=[f"{query}->{text}"],
    )


def query_variant(query: str) -> QueryVariant | None:
    """Translated retrieval variant for a predominantly German/English query."""
    if not enabled() or not query.strip():
        return None
    variant = lexicon_variant(query)
    if _flag("CROSSLINGUAL_LLM", False):
        return _llm_variant(query, variant)
    return variant


def _row_key(row: dict) -> tuple:
    return (row.get("path"), row.get("line"), row.get("heading"), row.get("text"))


def best_rank_variant(variant: QueryVariant) -> bool:
    """Short queries anchored by a proper noun repeat that anchor in the variant.

    Agreement between the two lanes is then not an independent vote, so the
    merge keeps the better rank instead of summing both (O-04: "Lena passport").
    Longer or unanchored queries keep the normal RRF agreement bonus.
    """
    return bool(variant.terms) and len(variant.terms) <= 3 and variant.terms[0][:1].isupper()


def merge_translated(
    original: list[dict],
    translated: list[dict],
    limit: int,
    w: float = 1.0,
    *,
    best_rank: bool = False,
):
    """Fuse a lane with its translated pass; the original copy of a row wins.

    A row in both lists normally adds both RRF terms. With ``best_rank`` it
    keeps the better rank instead (see :func:`best_rank_variant`).
    """
    scores: dict[tuple, float] = {}
    rows: dict[tuple, dict] = {}
    order: list[tuple] = []
    for rank, row in enumerate(original, 1):
        key = _row_key(row)
        if key in rows:
            continue
        rows[key] = row
        scores[key] = 1 / (RRF_K + rank)
        order.append(key)
    for rank, row in enumerate(translated, 1):
        key = _row_key(row)
        if key in rows:
            if "translated_rank" in rows[key]:
                continue
            existing = dict(rows[key])
            existing["engine_ranks"] = {**existing.get("engine_ranks", {}), "translated": rank}
            existing["translated_rank"] = rank
            # Legacy fusion sorts by score, so a better translated rank must raise it too.
            if best_rank:
                combined = max(existing.get("score", 0), w / (RRF_K + rank))
            else:
                combined = existing.get("score", 0) + w / (RRF_K + rank)
            existing["score"] = combined
            rows[key] = existing
            scores[key] = (
                max(scores[key], w / (RRF_K + rank))
                if best_rank
                else scores[key] + w / (RRF_K + rank)
            )
            continue
        rows[key] = {
            **row,
            "engine_ranks": {**row.get("engine_ranks", {}), "translated": rank},
            "translated_rank": rank,
        }
        scores[key] = w / (RRF_K + rank)
        order.append(key)
    position = {key: i for i, key in enumerate(order)}
    ranked = sorted(order, key=lambda key: (-scores[key], position[key]))
    merged = [rows[key] for key in ranked[:limit]]
    for row in merged:
        row.pop("translated_rank", None)
    return merged


# --------------------------------------------------------------------------- personal facts

_POSSESSIVE = frozenset(
    "my mine our ours your yours me i we us mein meine meinen meinem meiner meines unser "
    "unsere unseren unserem unserer unseres dein deine deinen deinem deiner ich wir uns mir "
    "mich".split()
)
_FAMILY = frozenset(
    "wife husband spouse partner son daughter child children kids kid mother mom mum father "
    "dad parents parent brother sister siblings grandmother grandma grandfather grandpa family "
    "baby frau ehefrau mann ehemann ehepartner partnerin sohn tochter kind kinder mutter mama "
    "vater papa eltern bruder schwester geschwister oma opa familie schwiegermutter "
    "schwiegervater schwiegereltern".split()
)
# Attributes that are personal facts on their own ("hosted dashboard preference").
_STRONG_ATTRIBUTE = frozenset(
    "preference preferences prefer prefers preferred favorite favourite favorites favourites "
    "birthday birthdays allergy allergies allergic bloodtype praferenz praferenzen vorliebe "
    "vorlieben bevorzugt bevorzuge bevorzugte lieblings geburtstag geburtstage allergie "
    "allergien blutgruppe geburtsdatum unvertraglichkeit".split()
)
_ATTRIBUTE = _STRONG_ATTRIBUTE | frozenset(
    "age born address live lives living phone diet health diagnosis diabetes medication "
    "medications doctor school kindergarten daycare kita employer hobby hobbies dislike "
    "dislikes wedding anniversary height weight alt alter adresse wohnen wohnt wohnort heisst "
    "heissen telefon gesundheit diagnose medikament medikamente arzt schule arbeitgeber hobby "
    "hobbys mag magst hochzeit jahrestag grosse gewicht ernahrung".split()
)
_STRONG_PHRASES = ("blood type", "date of birth", "how old")


# Extra vocabulary used only when ``PERSONAL_DETECT_V2`` is enabled.
_ATTRIBUTE_V2 = frozenset(
    "birthplace geburtsort passport passports reisepass reisepasse reisepasses ausweis "
    "personalausweis".split()
)
_STRONG_PHRASES_V2 = ("place of birth",)

# Owner-rule vocabulary used only when ``PERSONAL_DETECT_CONVENTIONS`` is enabled; it
# still needs a possessive/family word ("the convention for sending me files").
_ATTRIBUTE_CONVENTIONS = frozenset(
    "convention conventions rule rules konvention konventionen regel regeln".split()
)

# First-person singular words: the query is about the owner, not "our"/"your".
_FIRST_PERSON = frozenset(
    "my mine me i mein meine meinen meinem meiner meines ich mir mich".split()
)


_names_provider = None
_names_cache: frozenset[str] = frozenset()
_names_expires = 0.0


def set_personal_names_provider(provider):
    """Inject the preferred fact-store source and reset its five-minute cache."""
    global _names_provider, _names_expires, _names_cache
    _names_provider, _names_expires, _names_cache = provider, 0.0, frozenset()


def _fact_names():
    global _names_expires, _names_cache
    if _names_provider is None:
        return frozenset()
    now = time.monotonic()
    if now >= _names_expires:
        try:
            _names_cache = frozenset(
                fold(token) for name in _names_provider() for token in _TOKEN.findall(name)
            )
        except Exception:
            _names_cache = frozenset()
        _names_expires = now + 300
    return _names_cache


def personal_names() -> frozenset[str]:
    """Owner/family names from the preferred fact store and configuration.

    ``PERSONAL_FACT_NAMES`` is a comma-separated list; ``PERSONAL_FACT_NAMES_FILE`` is the
    path of a UTF-8 file with names separated by commas or newlines (``#`` starts a comment
    line). Both are merged. An unreadable file is ignored.
    """
    raw = os.getenv("PERSONAL_FACT_NAMES", "")
    path = os.getenv("PERSONAL_FACT_NAMES_FILE", "").strip()
    if path:
        try:
            with open(path, encoding="utf-8") as handle:
                lines = [ln for ln in handle.read().splitlines() if not ln.lstrip().startswith("#")]
            raw = raw + "," + ",".join(lines)
        except (OSError, UnicodeError):
            pass
    return _fact_names() | frozenset(
        fold(n.strip()) for n in raw.replace("\n", ",").split(",") if n.strip()
    )


def personal_query(query: str) -> tuple[bool, str | None]:
    """Detect questions about the owner/family's own facts and preferences.

    With ``PERSONAL_DETECT_V2=true`` a possessive ``'s`` counts like "my", configured names
    (see :func:`personal_names`) count like family words, and a few more attribute words
    (birthplace, passport, ID card) are recognised.
    """
    words = [fold(t) for t in _TOKEN.findall(query)]
    words = [w.strip(".'’-") for w in words]
    v2 = _flag("PERSONAL_DETECT_V2", False)
    possessive_s = False
    names: frozenset[str] = frozenset()
    if v2:
        possessive_s = any(w.endswith(("'s", "’s")) for w in words)
        words = [w[:-2] if w.endswith(("'s", "’s")) else w for w in words]
        names = personal_names()
    joined = " ".join(words)
    for phrase in _STRONG_PHRASES + (_STRONG_PHRASES_V2 if v2 else ()):
        if phrase in joined:
            return True, f"attribute:{phrase}"
    for word in words:
        if word in _STRONG_ATTRIBUTE or word.startswith("lieblings"):
            return True, f"attribute:{word}"
    possessive = next((w for w in words if w in _POSSESSIVE), None)
    if possessive is None and possessive_s:
        possessive = "'s"
    family = next((w for w in words if w in _FAMILY or w in names), None)
    attributes = _ATTRIBUTE | _ATTRIBUTE_V2 if v2 else _ATTRIBUTE
    if _flag("PERSONAL_DETECT_CONVENTIONS", False):
        attributes = attributes | _ATTRIBUTE_CONVENTIONS
    attribute = next((w for w in words if w in attributes), None)
    if possessive and family:
        return True, f"family:{possessive} {family}"
    if possessive and attribute:
        return True, f"attribute:{possessive} {attribute}"
    if family and attribute:
        return True, f"family:{family} {attribute}"
    return False, None


def owner_targeted(query: str) -> bool:
    """First-person singular query with no family word or personal name ("my passport")."""
    words = [fold(t).strip(".'’-") for t in _TOKEN.findall(query)]
    words = [w[:-2] if w.endswith(("'s", "’s")) else w for w in words]
    if not any(w in _FIRST_PERSON for w in words):
        return False
    names = personal_names()
    return not any(w in _FAMILY or w in names for w in words)


DEFAULT_PERSONAL_FACT_PATHS = "USER.md,MEMORY.md,memory/knowledge/work-preferences.md"


def personal_settings() -> dict | None:
    if not _flag("PERSONAL_FACT_BOOST", True):
        return None
    paths = [
        p.strip()
        for p in os.getenv("PERSONAL_FACT_PATHS", DEFAULT_PERSONAL_FACT_PATHS).split(",")
        if p.strip()
    ]
    try:
        rank = int(os.getenv("PERSONAL_FACT_RANK", "3"))
    except ValueError:
        rank = 3
    return {"paths": paths, "rank": max(1, rank)} if paths else None


def _best_chunk_index(rows: list[dict], path: str) -> int | None:
    """Index of the file's chunk with the strongest single-engine rank (earliest on ties).

    Lane position alone can pick a short lead-in chunk that matched weakly on many
    engines over the chunk that holds the fact (strong in one engine).
    """
    best: tuple[float, int] | None = None
    for i, row in enumerate(rows):
        if str(row.get("path", "")) != path:
            continue
        ranks = [r for r in (row.get("engine_ranks") or {}).values() if isinstance(r, int)]
        key = (float(min(ranks)) if ranks else float("inf"), i)
        if best is None or key < best:
            best = key
    return best[1] if best else None


def apply_personal_boost(rows: list[dict], paths: list[str], target_rank: int) -> list[dict]:
    """Lift the best chunk of each personal-fact file to at most ``target_rank``.

    Rows already at or above the target keep their position; only one chunk per
    file moves (in ``paths`` order, to consecutive slots), so the boost is
    bounded. Moved rows carry ``personal_fact_boost``.
    """
    rows = list(rows)
    slot = target_rank - 1
    for path in paths:
        index = _best_chunk_index(rows, path)
        if index is None:
            continue
        target = min(slot, len(rows) - 1)
        if index <= target:
            continue
        row = dict(rows.pop(index))
        row["personal_fact_boost"] = {"from_rank": index + 1, "to_rank": target + 1}
        # Legacy fusion sorts by score: never leave a lifted row below its new slot.
        row["score"] = max(row.get("score", 0), rows[target].get("score", 0))
        rows.insert(target, row)
        slot = target + 1
    return rows
