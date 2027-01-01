# Markdown Memory Index

[![CI](https://github.com/sebgru/openclaw-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/sebgru/openclaw-memory/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sebgru/openclaw-memory/graph/badge.svg?token=tFqDeZtUiu)](https://codecov.io/gh/sebgru/openclaw-memory)
[![License: MIT](https://img.shields.io/github/license/sebgru/openclaw-memory.svg?branch=main)](LICENSE)

A standalone, public-safe Markdown indexing service. It scans a directory, chunks Markdown, and serves hybrid lexical/semantic search. SQLite FTS5 is the default backend; Qdrant can be enabled for vector search.

## Quick start

```sh
docker compose up --build
curl -X POST http://localhost:8080/index
curl 'http://localhost:8080/search?q=release%20notes&limit=5'
# Search across the main index and (when configured) the archive:
curl 'http://localhost:8080/unified/search?q=release%20notes&limit=5&scope=all'
```

Configuration is supplied by environment variables: `DOCUMENT_ROOT`, `INCLUDE_PATTERNS`, `EXCLUDE_PATTERNS`, `SQLITE_PATH`, `QDRANT_URL`, `QDRANT_COLLECTION`, `EMBEDDING_DIMENSIONS`, `LOG_LEVEL`, and `PORT`. No credentials or deployment-specific paths are required. Optional Nimble reranking is separately configured and disabled unless `NIMBLE_RERANK_URL` is set. A separately mounted converted-Markdown corpus can be enabled with the `DOCUMENTS_*` variables below; the service indexes it but never converts or modifies source documents.

What this service is for, and what every change must preserve, is defined in [Requirements](docs/REQUIREMENTS.md).

An optional, default-disabled private fact layer provides authenticated draft/confirm capture and deterministic current-state resolution. See [Private fact capture](docs/FACTS.md) for configuration, APIs, and the instance-token / agent-side human-confirmation trust split (`confirmation.assurance=agent_asserted`, rank-zero tier `T0_owner_asserted`). Existing endpoints retain their network-isolation model; the new fact read/write routes additionally require a bearer token.

For a tiered memory layout, including a separate historical session archive and a human-reviewed promotion workflow, see [Tiered memory architecture](docs/MEMORY_ARCHITECTURE.md). Set `ARCHIVE_ROOT`, `ARCHIVE_SQLITE_PATH`, and optionally `ARCHIVE_QDRANT_COLLECTION` to enable the explicit `/archive/*` API.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DOCUMENT_ROOT` | `./documents` | Directory scanned for Markdown by `POST /index` |
| `INCLUDE_PATTERNS` | `**/*.md` | Comma-separated glob patterns of files to index |
| `EXCLUDE_PATTERNS` | workflow/archive exclusions described below | Comma-separated glob patterns of files to skip; setting this replaces the defaults |
| `SQLITE_PATH` | `memory.db` | SQLite database (FTS5) for indexed state |
| `QDRANT_URL` | unset | Enables vector search via Qdrant when set |
| `QDRANT_COLLECTION` | `memory` | Qdrant collection for the main index |
| `EMBEDDING_URL` | unset | OpenAI-compatible embedding endpoint; the built-in hash embedding is used when unset |
| `EMBEDDING_INDEX_PAUSE_FACTOR` | `0` | Indexing-only pause as a multiple of successful embedding request duration; disabled at 0 |
| `EMBEDDING_INDEX_PAUSE_MAX_SECONDS` | `0` | Maximum pause in seconds; disabled at 0. Both settings must be positive |
| `EMBEDDING_MODEL` | `default` | Model name sent to the embedding endpoint |
| `EMBEDDING_DIMENSIONS` | `128` | Vector dimensions for the embedding function |
| `ARCHIVE_ROOT` | unset | Enables the archive API; separate SQLite/Qdrant collections |
| `ARCHIVE_SQLITE_PATH` | `archive.db` | SQLite database for the archive index |
| `ARCHIVE_QDRANT_COLLECTION` | `memory-archive` | Qdrant collection for the archive index |
| `LEXICAL_BILINGUAL_EXPANSION` | unset | Set to `true` to append curated, exact-word German/English translations to broad FTS queries; exact, fuzzy and semantic searches retain the original query. This can change lexical ranking and recall. |
| `LEXICAL_HYPHEN_SPLIT` | `false` | Broad FTS queries also OR the parts (3+ characters) of hyphenated words next to the phrase, so `credit-data` also matches `credit` or `data` alone. Query side only; the stored index is unchanged and needs no reindex. Off: unchanged |
| `EXACT_MATCH_ID_TERMS` | `false` | In the exact-match/term-coverage bonus, query tokens containing a digit (2+ characters, e.g. `52` in `PR#52`, `qwen2`, `3b`) count as coverage terms and must match a whole word of the chunk or path; without it terms shorter than 3 characters are ignored and longer ones match as substrings. Off: unchanged |
| `CROSSLINGUAL_QUERY` | `true` | For German or English unified queries, builds a translated variant (curated DE↔EN lexicon with German compound splitting, e.g. `Leasingvertrag` → `lease contract`) and runs it as an extra lexical pass whose hits are RRF-fused (k=60) into the lane. Lexicon-produced German words of 5+ letters are prefix-matched (`leasing*`). Set `false` to disable |
| `CROSSLINGUAL_DIRECTIONAL` | `true` | The translated variant goes only to the lane whose content is in the target language: a German query (translated to English) searches the notes/`main` lane, an English query (translated to German) the `documents` lane. Avoids German tokens pulling off-topic hits into the mostly English notes lane. Set `false` to use the static `CROSSLINGUAL_LANES` list |
| `CROSSLINGUAL_LANES` | `main,documents` | Unified lanes that receive the translated pass. When set explicitly it overrides `CROSSLINGUAL_DIRECTIONAL`; when unset it is only used with `CROSSLINGUAL_DIRECTIONAL=false` |
| `CROSSLINGUAL_WEIGHT` | `1.0` | RRF weight of the translated pass, clamped to 0..1 |
| `CROSSLINGUAL_LLM` | `false` | Translate the variant with the local translation model (same client and local-host allowlist as mail dual-language search) instead of the lexicon; falls back to the lexicon on any error or timeout |
| `CROSSLINGUAL_LLM_URL` / `CROSSLINGUAL_LLM_MODEL` / `CROSSLINGUAL_LLM_TIMEOUT` | `http://ollama-rerank:11434` / `qwen2.5vl:3b` / `0.8` | Local endpoint, model and timeout (seconds) for `CROSSLINGUAL_LLM` |
| `PERSONAL_FACT_BOOST` | `true` | When a query asks for a personal fact (family, birthday, preference, address, health …; DE and EN), moves the best chunk of each `PERSONAL_FACT_PATHS` file up to `PERSONAL_FACT_RANK` in the main lane before rerank, fetching it with a path-restricted lexical pass if absent. Non-personal queries are unchanged |
| `PERSONAL_FACT_PATHS` | `USER.md,MEMORY.md,memory/knowledge/work-preferences.md` | Files eligible for the personal-fact boost (one chunk per file) |
| `PERSONAL_FACT_RANK` | `3` | Target 1-based rank for boosted chunks; rows already at or above it are not moved |
| `PERSONAL_DETECT_V2` | `false` | Widens personal-fact query detection (only matters while `PERSONAL_FACT_BOOST` is on): a possessive `'s` counts like "my" (`Lena's current address`), names from the fact store (preferred) and `PERSONAL_FACT_NAMES` / `PERSONAL_FACT_NAMES_FILE` count like family words, and `birthplace`, `place of birth`, `passport`, `Reisepass`, `Ausweis` and `Personalausweis` are recognised as personal attributes. A possessive `'s` plus a personal attribute word triggers the boost for any noun (`the shop's address`), so expect the occasional extra boost. With the flag off, detection is unchanged |
| `PERSONAL_DETECT_CONVENTIONS` | `false` | Treat first-person questions about a "convention" (e.g. how files should be sent to me) as personal-attribute queries, so personal-source boosts apply. Generic questions about conventions are unaffected. Off: unchanged |
| `PERSONAL_FACT_NAMES` | unset | Comma-separated first names of the owner and family (e.g. `Max,Lena,Paula`) used by `PERSONAL_DETECT_V2`. Matching ignores case and diacritics. No names are built in; keep real values in private configuration, not in the repository |
| `PERSONAL_FACT_NAMES_FILE` | unset | Path of a UTF-8 file with names separated by commas or newlines (lines starting with `#` are ignored), merged with `PERSONAL_FACT_NAMES`. An unreadable file is ignored |
| `AUTHORITY_PRIOR` | `false` | Authoritative-source prior for detected personal-fact queries. With `NIMBLE_RERANK_STAGE=fused`, the best row of each authoritative file below the rerank window is first moved to the window's tail (at most half the window), so the reranker scores it. After rerank and document-variant dedup, the first `AUTHORITY_PRIOR_MAX` authoritative rows (one per file) move up to `AUTHORITY_PRIOR_RANK`. Authoritative files are the generic `PERSONAL_FACT_PATHS`, plus curated files and documents derived from the fact store (below); no person-specific path is configurable. Off: unchanged |
| `AUTHORITY_PRIOR_RANK` | `1` | Target 1-based rank for lifted rows; authoritative rows already at or above it stay put |
| `AUTHORITY_PRIOR_MAX` | `1` | How many authoritative files are lifted per query |
| `AUTHORITY_PRIOR_POOL` | `5` | Maximum number of authoritative files moved into the rerank window |
| `AUTHORITY_RERANK_POOL` | `true` | Set `false` to skip the rerank-window step and keep only the post-rerank lift |
| `DOCUMENT_VARIANT_DEDUP` | `false` | Both modes. Keep the highest-ranked document and move related variants below the top 10; same directory and heading, with stems related by an underscore or hyphen suffix. Only copies originally in the top 10 are demoted; deep copies never move up. If there are too few unrelated candidates to fill the top 10, order is unchanged. |
| `DOCUMENT_VARIANT_DATED` | `false` | Requires `DOCUMENT_VARIANT_DEDUP`. Ignore a leading `YYYY-MM-DD` date in file stems when relating variants, and within the top 10 let a finality-marked variant (`signed`, `final`, `executed`, `unterschrieben`, `unterzeichnet` suffix) take its draft's slot before the draft is demoted. Off: unchanged |
| `ARCHIVE_SHORT_DEDUP` | `false` | RRF mode only. Also collapses session/archive rows of at least 20 characters that have the same heading and the same normalized text, so forked copies of one short message stop crowding the fused list. Rows without a heading, documents and notes are never merged this way. With the flag off, canonical deduplication is unchanged; see [Rank fusion](docs/RANK_FUSION.md) |
| `UNIFIED_FUSION_MODE` | `legacy` | `rrf` enables rank-only within/across-scope fusion (including per-corpus search endpoints), tier prior, metadata adjustments and canonical dedup; see [Rank fusion](docs/RANK_FUSION.md). Legacy remains default pending owner-labelled evaluation and consumer audit; tier rank offsets are 0/1/2/4 |
| `PROMPT_MIN_RELEVANCE` | `0.2` | Minimum normalized evidence score for `profile=prompt` |
| `PROMPT_MEMORY_QUOTA` | `3` | Maximum memory results in the prompt profile |
| `PROMPT_ARTIFACT_QUOTA` | `1` | Maximum artifact results in the prompt profile |
| `PROMPT_SESSION_QUOTA` | `2` | Maximum live-session results in the prompt profile |
| `PROMPT_ARCHIVE_QUOTA` | `1` | Maximum archive results in the prompt profile |
| `AUDIENCE_DEFAULT` | `private` | Audience applied when a request omits `audience`. Keep `private` until every caller sends `audience`, then set `group` (safe default). Unrecognised values fail closed to `group` |
| `AUDIENCE_MAX_FETCH` | `5000` | Maximum candidates one lane over-fetches to compensate for audience-excluded rows |
| `NIMBLE_RERANK_URL` | unset | Optional local Ollama base URL; enables Nimble only for `localhost`, loopback, `ollama-coder`, or `ollama-rerank` over HTTP. The service appends `/v1/systemone`. Unset/invalid values leave baseline ranking unchanged. |
| `NIMBLE_RERANK_TIMEOUT` | `3.0` | Nimble scoring budget per query in seconds (clamped to 0.05–4). This bounds the intended scoring budget, not total `/unified/search` latency; retrieval time and slow socket operations can add time beyond it |
| `NIMBLE_RERANK_EXACT_TRANSCRIPTS` | `false` | Exact-match rows from session archives join the rerank pool instead of staying pinned above it; exact-match rows from other sources stay pinned. Off: unchanged |
| `RERANK_SOURCE_MARGIN` | `0.10` | After the reranker, memory/artifact/document rows get this margin added to their rerank score, so a conversation row (archive/session) must beat a source row by more than the margin. Clearly answer-bearing conversation rows (score >= `RERANK_ANSWER_MIN_SCORE`, not a verbatim query echo) get the margin too. `0`: plain rerank-score order. Clamp `[0, 0.5]` |
| `RERANK_ANSWER_MIN_SCORE` | `0.9` | Rerank score from which a non-echo conversation row counts as answer-bearing for `RERANK_SOURCE_MARGIN` |
| `RERANK_TRANSCRIPT_ECHO_GUARD` | `true` | Conversation rows that contain the whole query verbatim (`exact_match`) are reranked instead of pinned (implies `NIMBLE_RERANK_EXACT_TRANSCRIPTS`) and lose `RERANK_TRANSCRIPT_ECHO_PENALTY` from their rerank score. Memory and document exact matches stay pinned. `0`: v1.39.0 behaviour |
| `RERANK_TRANSCRIPT_ECHO_PENALTY` | `0.10` | Rerank-score penalty for transcript echoes while the echo guard is on. Clamp `[0, 0.5]` |
| `NIMBLE_RERANK_COOLDOWN` | `30` | Seconds (clamped to 5–300) during which reranking is skipped and the baseline is returned immediately after a Nimble failure or timeout. A failure also starts at most one background warm-up request (60 s timeout, one at a time, per process) so the model can finish loading; a successful warm-up ends the cooldown early. Failed warm-ups are not retried until a later request fails after the cooldown |
| `NIMBLE_RERANK_MAX_CANDIDATES` | `10` | Maximum non-exact candidates scored per query (clamped to 1–50); exact matches are never sent to Nimble. Depths above ~20 usually need `NIMBLE_RERANK_CONCURRENCY` to fit the scoring budget |
| `NIMBLE_RERANK_CONCURRENCY` | `1` | Parallel Nimble scoring requests per query (clamped to 1–4). `1` keeps sequential scoring; all requests share the single `NIMBLE_RERANK_TIMEOUT` budget and any failure other than a per-candidate overflow still returns the baseline |
| `NIMBLE_RERANK_MAX_PASSAGE_CHARS` | `4000` | Maximum characters of each candidate sent to Nimble (clamped to 1000–8000), cut at the last whitespace when possible; the query is capped at 1000 characters. If Nimble still rejects a candidate with HTTP 400 (context overflow), it is retried once at half length and, if rejected again, ranked below all scored candidates in its original order; other candidates are still reranked |
| `NIMBLE_RERANK_STAGE` | `lanes` | RRF mode only. `lanes` reorders candidates within their scope lane slots before fusion; `fused` (opt-in) reranks the final fused order instead |
| `NIMBLE_RERANK_KEEP_ALIVE` | `-1m` | Ollama residency duration for scoring and background warm-up. See format and default below. |
| `TITLE_PROMOTE` | `false` | RRF mode only. After rerank, lifts results whose **file name** matches the query's content words (stopwords dropped; one-word queries need that word in the file name, longer queries need two words in the path) to at most rank `TITLE_PROMOTE_RANK`. For named-document questions where notes that merely mention the document outrank the document itself. Bounded: rows already in the top ranks stay, at most `TITLE_PROMOTE_MAX` rows move, only the top `TITLE_PROMOTE_SCAN` rows are considered. Moved rows carry `fusion_debug.title_match`. Adds no measurable latency |
| `TITLE_PROMOTE_RANK` / `TITLE_PROMOTE_MAX` / `TITLE_PROMOTE_SCAN` | `3` / `2` / `30` | Target rank, maximum rows moved per query, and candidate window for `TITLE_PROMOTE` |
| `TITLE_COMPOUND` | `false` | Also matches query words (5+ letters) *inside* German compound file names (`darlehen` → `Verbraucherdarlehen.md`, `leasing` → `Privatleasing.md`); without it only equal or prefix matches count. Only affects `TITLE_PROMOTE` |
| `DOCUMENTS_ROOT` | unset | Read-only converted-Markdown corpus; enables `/documents/*` |
| `DOCUMENTS_SQLITE_PATH` | `documents.db` | Separate document FTS/index-state database |
| `DOCUMENTS_QDRANT_COLLECTION` | `documents` | Separate document vector collection |
| `DOCUMENTS_INCLUDE_PATTERNS` | `**/*.md` | Comma-separated document globs |
| `DOCUMENTS_EXCLUDE_PATTERNS` | empty | Comma-separated document exclusions |
| `DOCUMENTS_CONTEXT_HEADER` | `false` | When truthy (`1`, `true`, `yes`, `on`), prepends a short `title \| date \| category` header to chunk text for embedding and FTS of newly (re)indexed documents. Off by default |
| `DOCUMENTS_DATE_FRONTMATTER_KEYS` | `document_date,doc_date,date,datum` | Comma-separated frontmatter keys consulted, in order, for the verified document date |
| `PROMPT_DOCUMENT_QUOTA` | `2` | Maximum document results in the prompt profile |
| `LOG_LEVEL` | `INFO` | Log verbosity (`DEBUG` also logs unchanged files) |
| `PORT` | `8080` | HTTP port the server listens on |

Person-specific authoritative files are not configured. With `AUTHORITY_PRIOR` on, they are derived from the fact store: the `curated_file` (workspace-relative) and `document` (documents-root-relative) provenance and evidence refs of current, owner-confirmed, non-restricted facts. They are used as ranking hints only, and no fact value is surfaced. A first-person query without a family word or name uses the owner's files. A query naming exactly one linked spouse or child uses that person's. Any other query uses only the generic `PERSONAL_FACT_PATHS`. `curated_file` refs must already be strict relative paths; anything else is ignored. A curated file is lifted only when it is among the main-lane candidates. A document missing from the documents lane is fetched by one path-restricted lexical pass and appended below the lane floor. Absolute refs under `DOCUMENTS_ROOT` are made relative. The derived list is cached for five minutes and refreshed after `/facts/confirm`. To add document or curated-file evidence to an existing fact without changing its value or ID, the owner confirms an `attest` draft (relative refs; see [docs/FACTS.md](docs/FACTS.md#attest-document-evidence-for-a-current-fact)).

`NIMBLE_RERANK_KEEP_ALIVE` accepts Go duration strings with a unit, such as
`60s` or `10m`. Negative durations (default `-1m`) keep Nimble loaded indefinitely.
An explicitly blank value falls back to `-1m`; bare integers are interpreted as
seconds (`60` → `60s`, `-1` → `-1s`), matching Ollama's numeric JSON semantics.
Both cases log a warning. This per-request value overrides the server's
`OLLAMA_KEEP_ALIVE`; keeping Nimble resident avoids cold loads during searches.

Run locally with Python 3.11+:

```sh
python3 -m unittest discover -s tests -v
python3 -m memory_store.server
```

The test command works directly from a checkout; the package source is added to the test path by `tests/__init__.py`.

The built-in embedding is a deterministic feature-hash baseline. It makes the service usable without a model; applications can provide a production embedding function to `Indexer` or use a Qdrant adapter with vectors generated by their own model.

## API

### Compatibility changes, including legacy mode

`legacy` remains the default ranking algorithm and preserves the pre-E.2
`low_confidence` behaviour: evaluate only the delivered rows, after profile
filtering/quotas and result truncation. Only `UNIFIED_FUSION_MODE=rrf` evaluates
confidence over the full fused candidate set before those steps. In RRF a weak
first row can therefore omit `low_confidence` when a strong candidate lies beyond
the limit. The confidence floor is unchanged. Query-log hardening applies to
both modes, including malformed HTTP requests.

Unified responses include `fusion: "legacy"|"rrf"`; `score` is an opaque ordering key and is not comparable across modes. Low confidence is computed before profile quotas and result truncation only in RRF mode. Unified search supports an opt-in [rank fusion mode](docs/RANK_FUSION.md). Add
`debug=1` to return numeric engine, candidate-legacy, pre/post-fusion and post-profile ranks in each result's `fusion_debug`
field in that mode. Queries and candidate text are not logged by this path. With `debug=1`, unified responses also
include `query_rewrite` (source/target language, method, variant text, prefix terms, translated words) when a
cross-lingual variant was used, and `personal_fact` (`detected`, `reason`, `boost`, paths, rank); boosted rows carry
`personal_fact_boost: {from_rank, to_rank}` (inside `fusion_debug` in RRF mode).

- `POST /index` scans and incrementally indexes Markdown files; response includes added, changed, removed, and unchanged counts.
  Unchanged files (same content digest) are skipped; each changed chunk is embedded once, outside the SQLite
  write transaction. A trigger that arrives while a run already holds the index lock returns `409` instead of
  queueing another pass.
- `POST /archive/index` starts the archive scan in a background task and returns `202` immediately with
  `{job_id, status: "running", started_at}`, so long runs no longer hit caller HTTP timeouts. While a scan is
  running (or another process holds the scan lock) a new trigger returns `409` (with the running `job_id`
  when it is this server's job). `GET /archive/status` includes a `reindex` object for the current or last
  job: `job_id`, `status` (`running`, `succeeded`, `failed`), `started_at`, `finished_at`, `error`
  (sanitized, no paths or SQL) and `counts` (`added`, `changed`, `removed`, `unchanged`) once finished; it is
  `null` before the first run and resets on restart. A missing or unset archive root is validated before the
  job starts and still returns `400` (`{"error": "archive root does not exist"}`). Existing callers that treat any `2xx` as success
  (for example `curl --fail`) need no change.
- A locked or busy SQLite database on `POST /index`, `POST /archive/index`, `GET /archive/status` and
  `GET /unified/search` returns a sanitized JSON `503` (`{"error", "retry_after"}`) with a `Retry-After`
  header instead of a `500`.
- `GET /search?q=...&limit=10` returns ranked results combining FTS5 and vector scores.
- `GET /unified/search?q=...&limit=10&scope=all&profile=tool` searches the main index and,
  when configured, the explicit archive and document indexes. `scope` may be
  `all`, `main`, `archive`, or `documents`. Results carry stable `source`
  labels (`memory`, `artifact`, `session`, `archive`, or `document`), a backend-independent result ID, and separate
  lexical/semantic score contributions. If one selected backend fails, the
  response remains successful with a `warnings` array describing the partial
  result set.
- **Bounded full-text query.** The OR query built from a prompt drops repeated terms. Only when more
  than 64 distinct terms remain does it also drop German and English stop words (unless nothing else
  is left) and keep at most 64: terms with a digit first, then longer ones, in their original order.
- **Audience filter (`audience=private|group`).** `/unified/search`, `/search`, `/archive/search` and
  `/documents/search` accept `audience`. The filter runs on lane candidates *before* ranking and the
  result limit (lanes are over-fetched, bounded by `AUDIENCE_MAX_FETCH`, default 5000), so excluded rows
  never starve the delivered results. For `group`, the word statistics behind `low_confidence` also count only the allowed paths, and the allowed paths are applied inside the full-text
  and vector queries themselves (no over-fetching), and a request with no allowed path returns at once
  without embedding or querying. An archive transcript is a group transcript when its path (the
  session key, e.g. `agent:main:telegram:group:<id>-1.md`) has a `group` or `channel` segment.
  - `private`: everything except group/channel session transcripts.
  - `group`: only archive rows from group/channel sessions. Private session transcripts, unknown
    path shapes, main workspace memory, personal documents, mail and fact lookups (`fact_*`) are
    excluded (`main`/`documents`/`mail` report `not_searched` with a warning). Strict by design; any
    unclear shape fails closed. Note a group audience may see transcripts of *any* group/channel
    session, not only its own.
  - Omitted `audience` uses `AUDIENCE_DEFAULT` (`private` by default for backward compatibility with
    adapters that do not send `audience`; any unrecognised value fails closed to `group`). Switch it to
    `group` once every caller sends an explicit audience. An invalid `audience` returns `400`.
- `/unified/search` also returns a `coverage` object with `main`, `archive`
  and `documents` keys, each `searched` (the backend ran without error),
  `unavailable` (selected by `scope` but not configured, or the backend
  failed) or `not_searched` (excluded by `scope`). It reflects actual backend
  calls, not the HTTP status. A `searched` backend may still have run
  lexically only: this is expected when no semantic backend is configured;
  when a configured semantic search fails, that is reported as a
  `<source>: semantic search unavailable, lexical (FTS) fallback used` warning
  while coverage stays `searched`. A top-level `degraded` object (for example
  `{"main": "lexical_fallback"}`) marks those sources too, so `searched` is not
  read as semantic-complete; it is omitted when nothing degraded. A sibling
  `degraded_reasons` object gives a sanitized, fixed-token reason per degraded
  source: `embedder_unavailable` (an `EMBEDDING_URL` is configured but the query
  could not be embedded; hash vectors are never substituted, the dense lane is
  dropped and only FTS runs) or `vector_backend_unavailable`. The embedder case
  also reads `<source>: semantic search unavailable (embedder unavailable), lexical (FTS) fallback used`.
  `/search`, `/archive/search` and `/documents/search` add the same `degraded`,
  `degraded_reasons` and `warnings` fields (only when degraded; healthy payloads
  are unchanged). Indexing no longer falls back to hash vectors when the embedder
  is down: see [Indexing while the embedder is down](#indexing-while-the-embedder-is-down).
  With no `EMBEDDING_URL`, the hash embedder is the configured one and is not
  reported as degraded. An unconfigured source selected by `scope`
  also adds `<source>: not configured`, so clients that ignore `coverage`
  still see the gap. Clients that ignore unknown fields are unaffected.
- `/unified/search` adds `low_confidence: true` and a `confidence_note` when no result has an exact match or meaningful lexical evidence and every semantic similarity is below `LOW_CONFIDENCE_SEMANTIC_FLOOR` (default 0.6), i.e. the query probably has no relevant match. Lexical evidence is meaningful when one row contains query content words (German and English function words excluded; lexicon translations count) carrying more than half of the query's inverse-document-frequency weight, so a shared common word does not count. A conversation transcript that only quotes a question of four or more words is ignored. Results are still returned. Queries whose terms all appear in a chunk (two or more terms) get `FULL_COVERAGE_BOOST` (default 1.0) so multi-identifier lexical matches rank above semantic-only hits.
- Each result's `provenance` carries `date` and `date_kind` when known: `document` (stored document date or an ISO date in the path), `modified` (file modification time, UTC) or `sent` (mail). Unknown dates are omitted.
- When reranking is enabled but fails, times out or is in cooldown, `/unified/search` adds a `rerank: ...` entry to `warnings`; results are then in search order.
- In legacy mode, when `NIMBLE_RERANK_URL` is configured, `/unified/search` may reorder only the bounded non-exact candidates using the `nimble:9b` `/v1/systemone` relevance choice. Exact matches retain their baseline order and precedence. Any timeout, transport/HTTP error (except a per-candidate HTTP 400 overflow, see `NIMBLE_RERANK_MAX_PASSAGE_CHARS`), or invalid Nimble response discards partial scores and returns the untouched baseline results with a `rerank:` warning; coverage, provenance, scores, and confidence fields are not recalculated. This option does not alter the confidence floor. Keep it unset to disable reranking. In RRF mode, canonical groups are selected before Nimble and its within-scope order is then fused using the soft rank offsets; final `score` values are recalculated (see the rank-fusion documentation). With `NIMBLE_RERANK_STAGE=fused`, Nimble instead reorders the final fused list directly (same all-or-nothing fallback).
- When `NIMBLE_RERANK_URL` is configured, `/unified/search` also returns a top-level `rerank` object describing what Nimble did for that request: `status` is `applied`, `failed` (with `reason` `deadline` or `error`), `cooldown` (skipped because a recent failure is still cooling down), or `skipped` (fewer than two non-exact candidates); `candidates` is the number of rows sent to Nimble and `ms` the scoring time for `applied`/`failed`. Failures are also logged as a warning. With reranking disabled the field is omitted, so default payloads are unchanged.
- `profile=tool` preserves the broad, backward-compatible result set.
  `profile=prompt` applies normalized evidence thresholds and per-source quotas
  so automatic recall cannot be dominated by one corpus. Thresholds apply to
  `relevance_score`, not the small reciprocal-rank-fusion (`score`) values.
- Search results include the combined `score` plus separate `lexical_score` and
  `semantic_score` reciprocal-rank contributions, raw `lexical_evidence` and
  `semantic_similarity`, and a normalized `relevance_score` for diagnostics.
- Results under `outputs/` are labeled with `source: "artifact"`; register
  generated files in `outputs/INDEX.md` so their metadata is searchable. The
  generated files themselves are not parsed as memory.
- `GET /healthz` is a cheap liveness/readiness probe: it opens the database read-only (`database.integrity: not_checked`), returns exact `files`, index freshness and `age_seconds`, and skips `integrity_check`, chunk/FTS counts and vector diagnostics. Used by the Docker `HEALTHCHECK`.
- `POST /archive/index`, `GET /archive/search`, and `GET /archive/status` operate on the separately configured historical archive.
- `POST /documents/index`, `GET /documents/search`, and `GET /documents/status`
  operate on a separately configured converted-Markdown corpus. The index call
  accepts `{"max_files":250}` (1–10000) so an initial backfill is bounded and
  resumable. It detects new, changed, renamed, and deleted paths, isolates
  per-file errors, and retains the last successfully searchable version when a
  read, embedding, or vector write fails.
- `GET /documents/errors?limit=100` exposes the files that failed indexing
  without requiring direct database access. Each entry carries the exact
  relative `path`, `status`, the sanitized `error_class` and `error_message`
  (absolute path prefixes are stripped and messages are truncated to 1000
  characters), and the `last_attempt_at`/`last_success_at` timestamps. `limit`
  is bounded to 1–1000; the endpoint returns `404` when the document corpus is
  not configured. `GET /documents/status` includes the same list inline as
  `errors` together with the `files_with_errors` count.
- `GET /documents/parity?limit=256&after=<cursor>` is a read-only, exact
  document/vector parity walk (unlike the sampled `/documents/status`). Each
  call checks one keyset page of chunk ids (`id > after`, ordered by id,
  `limit` 1–1000, default 256) against Qdrant and returns `checked`, `missing`,
  up to 20 `missing_ids`, `chunks_total`, `next_cursor`, and `complete`. Repeat
  with `after=<next_cursor>` until `complete` is `true`; sum `checked` and
  `missing` for the totals. A walk is only a full verdict once it has finished,
  and rows added or removed mid-walk may be missed or counted once. Cost is one
  indexed SQLite page read, one `COUNT(*)`, and one Qdrant point lookup per
  page; nothing is written and no embeddings are computed. Errors: `400` for a
  bad `limit`/`after`, `404` when documents or Qdrant are not configured,
  `502` when Qdrant fails, `503` when the database is busy.
- `POST /documents/reconcile` uses the same explicit `{"confirm":true}` vector
  repair contract as the main/archive reconciliation endpoints.
- `GET /status` reports full SQLite integrity (`PRAGMA integrity_check`), index freshness (`last_index_started_at`, `last_index_completed_at`, `last_index_error`, `age_seconds`), and — when Qdrant is configured — vector parity diagnostics (`points`, `chunks`, `missing_vectors`).
- `POST /reconcile` (or `/archive/reconcile`) repairs missing Qdrant points only when sent with `{"confirm":true}`; it is operator-controlled, locked, and never deletes or replaces existing points. An optional `limit` (1–10000, default 1000) bounds how many missing points are upserted per call; the response reports `reconciled` and `remaining` counts.
- `GET /promotion/candidates` lists queued candidates with `bytes` and an `eligible` flag (files over 256 KiB or empty are ineligible, with a `reason`); `POST /promotion/promote` promotes one only with an explicit `approved_by` value and never overwrites an existing destination.

SQLite maintenance is setup-independent: `python -m memory_store.maintenance backup --source memory.db --destination backups/memory.db` creates a consistent backup and verifies both the backup and a temporary restore. Schedule this command externally if desired; the service never promotes candidates automatically.

For a locked deployment-side archive run, use `scripts/archive-maintenance.sh`
with `MEMORY_ENDPOINT` set. It calls only `POST /archive/index` and exits
without overlapping an existing run.

To bootstrap an existing session corpus into the archive, use
`scripts/import_session_archive.py --source-root <corpus-dir> --destination
<archive-dir> --manifest <manifest.json>`. It accepts only the generated
corpus format (each line starting with `[<jsonl-path>#L<n>]`), never
overwrites existing destination files, and writes a SHA-256 manifest.

To archive a session fetched through chunked `sessions_history` pages, save each
response as a JSON file and run `scripts/import_history_pages.py --source-root
<pages-dir> --destination <archive-dir> --manifest <manifest.json>
[--session-key <key>] [--allow-lossy]`. Output is chronological regardless of
filename (ordered by `__openclaw.seq`, else page `offset`), and overlapping
pages are de-duplicated by message id. Pages flagged `truncated`,
`contentTruncated` or `contentRedacted` are rejected unless `--allow-lossy` is
given. Existing destination files and an existing manifest are never
overwritten. The script does not index; run `POST /archive/index` afterwards.

Only Markdown files are read. Symlinks are ignored. Normal indexing excludes
`memory/dreaming/`, `memory/.dreams/`, digests, handoffs, system-health output,
review candidates, archives, and `exchange/` at any depth. File paths in
results are relative to the configured document root. **Important:** supplying
`EXCLUDE_PATTERNS` replaces these defaults. Deployments such as Docker Compose
that set it explicitly must copy the complete hygiene list or remove the
override to inherit future safe defaults.

## Logging

The service logs to stdout: startup configuration, HTTP access lines (without query strings), search outcomes (limit, result count, latency), index outcomes (added/changed/removed/unchanged counts), per-file indexer decisions, and errors with tracebacks. `LOG_LEVEL` controls verbosity (`INFO` by default; set `DEBUG` to also log unchanged files during indexing). Malformed HTTP requests log a generic rejection without raw request text. Semantic-search failures that fall back to FTS5 are logged as warnings and, on `/unified/search`, surfaced in `warnings`.

When Qdrant is configured, SQLite remains the durable source of indexed state and Qdrant is updated after each SQLite commit. The two systems do not share a transaction; a failed Qdrant request can therefore leave semantic results temporarily stale. `/status` exposes full parity diagnostics; routine `/documents/status` and `/archive/status` use sampled vector diagnostics and omit expensive whole-database integrity, chunk-count, and FTS-parity scans (`integrity: not_checked`, chunk/parity fields are null or marked sampled). The smaller file count remains exact. Run the explicit database `verify` command for a full integrity check. Use the explicit, locked reconciliation endpoint to add missing points; it never deletes points. Search falls back to SQLite FTS5 during a Qdrant or embedding outage. `/unified/search` reports this per source as a warning (coverage stays `searched`).

### Reconciliation workflow

1. Check parity: `curl http://localhost:8080/status | jq .vectors` — `missing_vectors > 0` means some indexed chunks lack Qdrant points.
2. Repair: `curl -X POST http://localhost:8080/reconcile -d '{"confirm":true}'` — upserts only missing points (deterministic UUIDs derived from chunk IDs), never deletes or overwrites.
3. Re-check: `missing_vectors` should now be `0`.

The endpoint takes a file lock (`<db>.vector-reconcile.lock`), so concurrent calls serialize. Do not schedule it automatically; run it only after diagnostics report missing vectors.

## Index write resilience

Indexing keeps a run progressing when a single file, embedding request, or
vector write fails:

- **Batched vector writes.** Qdrant upserts are sent in batches of 256 points
  (`QdrantStore.DEFAULT_BATCH_SIZE`, overridable with the `batch_size`
  constructor argument) instead of one oversized request, so a corpus with
  thousands of chunks no longer exceeds Qdrant's request-size limit.
- **Validated embeddings with retry.** `EmbeddingClient.embed` rejects vectors
  with the wrong dimension count or non-finite (`NaN`/`Inf`) values and retries the
  embedding service up to three times with exponential backoff. When every attempt
  fails it raises `EmbedderUnavailable` (it no longer substitutes hash vectors);
  index runs then leave the chunks pending, see
  [Indexing while the embedder is down](#indexing-while-the-embedder-is-down).
- **Serialized SQLite writes.** Every `SQLiteStore` mutation
  (`set_index_metadata`, `upsert_file`, `upsert_file_precomputed`,
  `delete_file`) runs under a single re-entrant lock (`SQLiteStore.write_lock`)
  and commits through the sqlite3 connection context manager instead of an
  explicit `BEGIN`/`COMMIT`/`ROLLBACK`. Because the shared
  `check_same_thread=False` connection is never committed mid-transaction by
  another writer, this avoids `cannot commit - no transaction is active` errors,
  and a failure inside the context manager rolls back automatically. Callers
  that run their own multi-statement writes — such as the document indexer's
  `document_file_state` table — hold the same lock so they cannot interleave
  with an in-flight store transaction.

Failures stay visible: per-file errors are recorded and exposed through
`GET /documents/errors` (and inline in `GET /documents/status`), and the last
successfully searchable version of a file is retained when a re-index fails.
Failed paths are retried on the next scan even when their content digest is
unchanged, so a transient failure after a successful index cannot leave
`files_with_errors` reporting that file forever. State rows whose path is no
longer on disk and was never indexed are purged during the same scan, so a
deleted or renamed file cannot pin `files_with_errors` above zero either.

## Indexing while the embedder is down

With `EMBEDDING_URL` set, hash vectors share no vector space with the real
embeddings, so indexing never writes them into a real vector collection. When
embedding fails (`/index`, `/archive/index`, `/documents/index`, and the mail
index build):

1. `EmbeddingClient` retries each text up to three times with short exponential
   backoff (0.5 s, 1 s). After the first exhausted retry cycle the run stops
   calling the endpoint, so a dead embedder costs one cycle per run, not one per chunk.
2. The affected chunks are still written to SQLite and the FTS indexes (lexical
   search keeps working) with a NULL vector, and are recorded in the
   `pending_embeddings` table together with the exact text to embed (including the
   documents context header). Nothing is sent to Qdrant for them. The file digest is
   recorded as usual, so unchanged files are not re-chunked.
3. Every later index run first re-embeds up to `BACKFILL_BATCH` (256) pending chunks,
   writes them to Qdrant, and only then stores the vector in SQLite and clears the
   marker. If the vector store write fails, the chunks stay pending.
   Re-indexing or deleting a file drops its pending rows.

Reporting uses fixed tokens, never exception text. Index responses are unchanged when
healthy; when degraded or backfilling they add `embedder` (`ok` or
`embedder_unavailable`), `pending_embeddings` (chunks still waiting) and `backfilled`
(chunks embedded by this run). `/status`, `/documents/status` and `/archive/status`
report `embedding.pending`, and `index.embedder_state` records the last run's outcome.
The background `POST /archive/index` (202) job shares this path: its `reindex.counts` in
`/archive/status` carry the same `embedder`, `pending_embeddings` and `backfilled` fields.
`/reconcile` returns `503 {"error": "embedder_unavailable"}` instead of reconciling with
substitute vectors. The mail index build's vector publish step raises
`EmbedderUnavailable` and is retried by the next run (its queue is kept).

Limits: a pending chunk has no dense vector until the embedder returns, so it is found
by lexical search only; the backfill runs as part of the next index trigger (there is no
separate timer); and with no `EMBEDDING_URL` the hash embedder stays the configured
embedder and nothing changes.

## Chunker version and re-chunking

`CHUNKER_VERSION` (in `memory_store/chunker.py`) is bumped whenever chunk
boundaries, chunk text or line anchors change. Version 2 anchors each chunk at
its first text line (v1.38.0).

- **Main, archive and mail indexes.** The stored file digest is SHA-256 of the
  chunker version plus the file content. After upgrading to a build with a new
  chunker version, the first `POST /index` (and `POST /archive/index`, and the
  next mail index run) re-chunks and re-embeds every file once, reporting them
  as `changed`; later scans skip unchanged files again. The work is per file
  and committed file by file, so an interrupted scan resumes where it stopped.
  The one-time cost is one embedding call per chunk of the corpus.
- **Documents.** The chunker version is part of the recorded document index
  profile (`meta<N>|chunker<N>|header=..|datekeys=..`). Normal document scans
  never re-index unchanged files; existing document chunks keep their old line
  anchors until the bounded re-index (see [Re-index command](#re-index-command))
  is run with approval.

## Converted-document deployment

Keep the existing conversion pipeline unchanged. Mount only its Markdown
output into this service, read-only, and give the document index separate
storage:

```yaml
environment:
  DOCUMENTS_ROOT: /data/documents/converted
  DOCUMENTS_SQLITE_PATH: /data/index/documents.db
  DOCUMENTS_QDRANT_COLLECTION: tenant-documents
  DOCUMENTS_INCLUDE_PATTERNS: "**/*.md"
  PROMPT_DOCUMENT_QUOTA: "2"
volumes:
  - /host/workspace/converted:/data/documents/converted:ro
  - memory_data:/data/index
```

Use the existing `QDRANT_URL`, `EMBEDDING_URL`, `EMBEDDING_MODEL=bge-m3`, and
`EMBEDDING_DIMENSIONS=1024`. The document database and collection must not be
shared with the main or archive indexes. Repeated bounded calls to
`POST /documents/index` complete the initial backfill; subsequent calls skip
unchanged files using stored size, nanosecond mtime, and SHA-256 metadata.

## Document metadata for ranking

Each chunk in the documents scope carries four deterministic metadata fields
(no LLM, no network). They are stored in the document database and returned
by `/documents/search` and `/unified/search` (scope `documents`) next to the
usual result fields; chunks indexed before the migration omit them.

| Field | Values | Source |
| --- | --- | --- |
| `doc_date` | `YYYY-MM-DD` or `null` | Frontmatter date key, a labelled date in the content (for example `Datum:`, `Invoice date:`, `Rechnungsdatum:`), or a date pattern in the file name. Never file mtime or conversion time; birth and due dates are ignored |
| `category` | `family`, `home`, `finance`, `insurance`, `vehicle`, `health`, `work`, `other` | Path segments first, then keywords (German and English); content keywords need at least two hits; ties resolve by fixed precedence (see below) |
| `ocr_quality` | `0.0`-`1.0` or `null` | Share of plausible words and clean characters; low for symbol noise and digit/letter confusions. Fairly clean text scores above 0.9 |
| `language` | `de`, `en`, `ru`, `other` | Stop-word and script detection |

Limitations: `ocr_quality` cannot detect subtle letter substitutions that still
produce word-like tokens; `category` is a keyword heuristic and falls back to
`other` when nothing matches. When several categories score equally, the
first in this fixed precedence wins: insurance, vehicle, health, finance, work,
home, family (for example `versicherung-kfz.md` is `insurance`). Dates are only
taken when explicitly labelled; labels such as birth, due, valid-until or
created/modified are skipped, and uncertain cases stay `null`.

### Migration

Opening an existing `documents.db` adds the four columns
(`ALTER TABLE ... ADD COLUMN`) and an index on `chunks(path)`. No rows are
rewritten or removed; legacy chunks keep `NULL` metadata until their file is
re-indexed. The step is idempotent. The main and archive databases are not
touched. Rolling back to an image without this change requires restoring the
pre-migration `documents.db` copy, because the old image inserts with a
positional column list.

### Metadata header (off by default)

With `DOCUMENTS_CONTEXT_HEADER` unset or false, chunk text sent to the
embedder, the FTS columns, the vector payload and the chunk ids are exactly
what they were before this feature; deploying the image changes no ranking and
does not trigger a re-index. When enabled, the header is added to the embedding
input and the FTS heading column of files that are subsequently indexed;
stored heading, body and chunk ids are unchanged.

### Re-index command

Normal scans skip unchanged files. After changing `DOCUMENTS_CONTEXT_HEADER`
or `DOCUMENTS_DATE_FRONTMATTER_KEYS` (both are part of the recorded index profile),
after upgrading to a build with a new metadata or chunker version (also part of
the profile), or to backfill metadata for existing chunks, run the bounded, resumable
re-index; each call processes up to `max_files` files whose recorded index
profile differs from the current one:

```bash
curl -s -X POST http://localhost:8080/documents/index \
  -H 'Content-Type: application/json' \
  -d '{"reindex": true, "max_files": 100}'
# repeat until the response reports "pending": 0
```

`reindex` must be a JSON boolean. Do not run this against a live deployment
without approval.

### Operational approvals

Enabling the flag (configuration), restarting the service, building or
rebuilding an index, and pushing, opening or merging a pull request each
require explicit owner approval (C5). Nothing in this feature performs them
automatically.

## CI/CD

- **CI** (`ci.yml`): Ruff lint and format check, mypy type check, pytest with coverage (≥ 99%), Codecov upload, Docker build verification
- **Release** (`release.yml`): triggered only on version tags (`v*.*.*`); runs tests, builds the Python package, and creates a GitHub Release with the wheel and sdist attached

To publish a release, bump `version` in `pyproject.toml` on a `chore/release-vX.Y.Z`
branch, merge that PR to `main`, then tag the merge commit and push the tag:

```sh
git tag -a v1.45.0 -m "Release v1.45.0"
git push origin v1.45.0
```

## Development

This repository includes a VS Code devcontainer with the same local development tools used by CI.

```sh
# Install dev dependencies
pip install -e .[dev]

# Lint
ruff check src tests

# Format
ruff format src tests

# Type check
mypy src

# Tests
pytest

# Tests with coverage
pytest --cov=memory_store --cov-report=term-missing
