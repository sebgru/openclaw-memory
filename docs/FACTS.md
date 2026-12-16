# Opt-in private fact capture

This lane is **disabled by default**. Existing index/search endpoints and their
network-isolation authentication assumptions do not change. No live fact store,
importer, automatic extraction, profile injection, or deployment is enabled by
this implementation.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `MEMORY_FACTS_ENABLED` | `false` | Enable new fact routes (`true`, `yes`, `1`) |
| `MEMORY_FACTS_SQLITE_PATH` | `/data/facts.db` | Separate private SQLite file; configured overrides must be absolute, never an index DB |
| `MEMORY_FACTS_WRITE_TOKEN` | unset | Bearer secret for **all** fact routes, including reads |
| `MEMORY_FACTS_WRITE_TOKEN_FILE` | unset | Secret-file alternative; takes precedence; unreadable/empty fails closed |
| `MEMORY_FACTS_RECENCY_DAYS` | `60` | Conversation recency window |
| `MEMORY_FACTS_TIMEZONE` | `UTC` | Owner calendar timezone for derived ages |

No DB file is created on import, disabled operations, draft creation, or an unused
lane's read. The first enabled confirmation/ingest creates a mode-0600 file. Use
a private directory/volume and one DB/token per OpenClaw instance/principal. A
restart loses pending drafts; it does not promote them. Do not share the DB,
network, or bearer secret between principals. The token is sampled at startup;
rotating its file requires a service restart through the deployment's normal gate.
No token values are logged or returned. The bearer scheme is case-sensitive
(`Bearer`). Token length, pre-existing file modes and rate limiting remain
operator responsibilities on the isolated network; creation mode is not a
permission audit of an existing DB or token file.

## Trust split (important)

The authenticated principal is the **OpenClaw instance**, not a human owner. The
service checks a constant-time bearer comparison before parsing private writes
or retrieving facts. Missing/wrong credentials return 401. If enabled without a
configured readable nonempty token, every fact read/write returns 503 and startup
logs a warning. Existing routes retain their existing authentication behavior.
TLS/network isolation is still necessary; do not expose the internal HTTP service
to the internet.

The trusted agent must authenticate the human owner and establish an owner-private
session using transport metadata, not payload claims. It must bind the owner's
unambiguous approval to the exact displayed unexpired draft, perform semantic
secret screening, and send only that operation for confirmation. The service
cannot authenticate a person's `yes`, inspect chat reply metadata, verify source
truth, or establish an audience from `origin.audience` or `confirmation.by`.
**Those fields and `confirmation.session_ref` are supplied provenance, not proof
of human identity.** A compromised instance token can assert false owner facts.
Persisted owner assertions include `confirmation.assurance: "agent_asserted"`;
this field is required on stored owner facts (the service supplies it on confirm).
Resolved rank zero is named `T0_owner_asserted`, not a claim of a human-verified
curated file. Consumers must preserve this caveat along with provenance.
Group/unknown/other-principal turns must never call this lane. Restricted facts
are explicit-request-only, not automatic profile material. No automatic profile
injection is implemented here.

## API

All routes below exist only while the flag is enabled. Include
`Authorization: Bearer <configured secret>`. Responses and source pointers are
private. Never forward them into a group or another principal's context.

### Draft then confirm

`POST /facts/drafts` accepts a draft without server-owned `draft_id`, `expires_at`
or `will_supersede`. Synthetic example:

```json
{
  "action": "add",
  "subject": "person:owner",
  "predicate": "employment.employer",
  "value": "Example Organization",
  "value_type": "string",
  "unit": null,
  "valid_from": null,
  "privacy_class": "employment",
  "origin": {
    "session_ref": "session:example#proposal-message",
    "audience": "owner_private"
  }
}
```

Returns a `CaptureDraft` with an opaque ID, 24-hour expiry and computed target
list. Drafts are volatile, limited to 100 pending per process, never stored in
SQLite. Expired values are pruned on draft creation, reads and confirmation
attempts (including malformed confirmations), not just on a new draft. This is
operation-triggered pruning, not an idle background timer; restart drops all
pending values. Invalid/secret-like drafts fail before storage. Unknown/custom predicates
are blocked pending registry review; derived ages and volatile health snapshots
cannot be stored. Registry types, units, minimum privacy, set item keys, known
observation dates and exclusive interval ordering are checked. Dates use exactly
`YYYY-MM-DD`; timestamps use RFC3339 calendar date, `T`, `HH:MM:SS`, optional
fraction and mandatory `Z`/numeric offset. Invalid calendar dates/times, compact
dates, ISO-week forms, timezone-naive times and leap seconds are rejected before
a draft can be retained. Timestamp format validation is a declared runtime
dependency; the JSON Schema library is imported only on validation, not on the
disabled server startup path. Provenance has
no excerpt field; nested `excerpt` fields are rejected as well.

The agent displays the exact value, privacy, effective date, action and target
changes, then waits for a draft-bound owner reply (`yes`/`ja`/`да`/`ok`/👍 only
when unambiguous). Generic acknowledgement of another topic is insufficient.
Editing creates a fresh read-back; no approval means no fact write.

`POST /facts/confirm`:

```json
{
  "draft_id": "d_0123456789abcdef",
  "confirmation": {
    "by": "owner",
    "at": "2026-11-22T12:00:00Z",
    "session_ref": "session:example#confirmation-message"
  }
}
```

The draft ID, a distinct nonempty confirmation message in the same session,
and a confirmation timestamp between draft creation and now are required.
Expired/replayed/changed-target confirmations fail. This is transport validation,
not verification of the human message. Confirmation creates an owner-stated
fact or applies an approved lifecycle transition atomically with value-free audit
events. Curated-file edits are always separate reviewed diffs; this API never
writes workspace memory files.

### Lifecycle actions

- `add`: new state assertion or dated series observation. Distinct set keys are
  independent; series observations do not supersede prior dates. Differing owner
  claims without an explicit transition become linked conflicts, not a recency
  vote. Duplicate owner claims are rejected rather than creating duplicate current
  records; an explicit refresh operation can be added separately. Existing
  mutable state/set assertions can be re-confirmed via an explicitly displayed
  same-value `replace` with a known effective date; series can add a new dated
  observation. This is not an invisible freshness refresh.
- `replace`: state or same set key only, with a known `valid_from`. Server computes
  `will_supersede` from open-ended owner assertions only; unreviewed document/mail
  claims are not turned into proven historical states. Confirmation closes the
  explicitly displayed owner intervals at the stated date
  and creates symmetric replacement links. Unknown dates never close history.
- `end`: existing state/set targets plus a non-null exclusive `valid_to`; no new
  positive claim. The target value in the read-back must match. Other keys survive.
- `retract`: targets and matching read-back value; no new positive claim. This
  conservative implementation uses forget semantics for every retraction: purge
  payload with SQLite secure-delete, retain a minimal value-free tombstone and
  keyed source/slot suppression hash, and remove pending same-slot drafts.
  Ended/superseded history can also be forgotten. Re-extraction of the suppressed
  source/slot is rejected; a new explicitly confirmed owner assertion is allowed.
  Forgetting a replacement never resurrects its superseded predecessor: its old
  exclusive end remains, and now-tombstoned link IDs may remain for audit/history.
  A new assertion needs its own proposal/confirmation.
- `attest`: attach document or curated-file evidence to one existing fact (see below). The fact
  keeps its ID, value, validity, privacy, confirmation and provenance; only
  `evidence[]` grows.

### Attest: document evidence for a current fact

Which documents and curated files back a fact is personal knowledge, so it
lives on the fact, never in configuration. An `attest` draft names exactly one
target and the documents or curated workspace files that support it:

```json
{
  "action": "attest",
  "target_fact_ids": ["f_0123456789abcdef"],
  "subject": "person:owner",
  "predicate": "identity.full_name",
  "value": "Example Person",
  "value_type": "string",
  "unit": null,
  "valid_from": "2020-01-01",
  "privacy_class": "personal",
  "evidence": [
    {"kind": "document", "ref": "Identity/2025-03-14_Example_Passport_Scan.pdf",
     "evidence_date": "2025-03-14"},
    {"kind": "curated_file", "ref": "notes/example-registry.md", "evidence_date": null}
  ],
  "origin": {
    "session_ref": "session:example#proposal-message",
    "audience": "owner_private"
  }
}
```

- `evidence` is allowed only on `attest`, which requires it (1–20 items) and
  exactly one `target_fact_ids` entry. Items take only `kind` (`document` or
  `curated_file`), `ref` and an optional `evidence_date` (date or `null`); no
  excerpts, locators or other keys.
- `ref` is a POSIX path relative to `DOCUMENTS_ROOT` (`document`) or to the
  indexed workspace (`curated_file`): no leading `/` or `~`, no
  drive letter, URL, backslash, empty/`.`/`..` segment, surrounding whitespace,
  or control/format character; at most 512 characters. Absolute paths are
  rejected, not rewritten.
- When the documents lane is configured, each `document` ref must exist in its
  index (`files.path`). Each `curated_file` ref must exist in the main
  (workspace) index. If an index cannot be read, the draft fails closed.
- The target must be the open-ended (`valid_to` null) `current`, `owner_stated`
  fact of the slot. The read-back `value`, `value_type`, `unit`, `valid_from` and
  `privacy_class` must equal the target's, so the owner sees what is being
  attested. A draft `valid_to` is refused. Static predicates such as
  `identity.date_of_birth` can be attested.
- Refs are de-duplicated by `(kind, ref)` within the draft and against the
  target's existing document/curated-file provenance and evidence. The returned draft lists only new refs. If
  none are new, the draft fails (`evidence already attested`). The fact's
  `evidence` list is capped at 20; an attest that would exceed it fails.
- `/facts/confirm` re-checks the target and recomputes the new refs. A target
  that was replaced, ended, retracted or concurrently attested fails, and a
  fresh draft is needed. On success the evidence items are appended with
  `extractor: "owner_attest"`, a lifecycle row `attest` (`current` → `current`)
  is recorded, and the response is `facts: [<updated fact>]` with the same
  `fact_id`. Stored evidence can only be appended to; reordering, removal and
  any other field change remain refused as claim mutation.
- Like every confirm, it refreshes the authority-source cache. The
  authority prior then sees the new refs (see the README): `document` refs as
  authoritative documents, `curated_file` refs as authoritative curated files
  for that fact's person.

#### OpenClaw adapter payload (follow-up in openclaw-memory-adapter)

The adapter (`memory_fact_propose`/`memory_fact_confirm`) lives in a separate
repository. Until it is updated, the tool path cannot create attest drafts. It
needs:

- `attest` in the `action` enum and an optional `evidence` parameter
  (`[{kind:"document"|"curated_file", ref, evidence_date?}]`) passed through
  unchanged (no path rewriting; refs must already be relative).
- For `attest`, `target_fact_ids` must contain exactly the one current fact ID,
  and value/value_type/unit/valid_from/privacy_class must be copied from
  `GET /facts/current`.
- The read-back must show the target ID, the unchanged value and the list of
  new refs returned in the draft's `evidence`.
- The existing single-pending-draft rule and five-minute confirm window apply
  unchanged.

`POST /facts/end` and `/facts/retract` are action-checked aliases for **draft
creation**, not bypasses for confirmation. They take the corresponding draft
payload with `target_fact_ids`. `/facts/drafts` accepts all five actions.
The service returns generic errors without echoing private payloads. Append-only
lifecycle rows record timestamp, instance actor, IDs, action and prior/new status;
claim values are immutable except physical purging on forget. These events are
not a complete belief-time replay API. Backups and external views/caches require
a separate forgetting policy before restoring or activating an adapter; deleting
the current file's value does not erase external copies.

### Current-state lookup and unified-search integration

`GET /facts/current?subject=person:owner&predicate=employment.employer`

Optional: `item_key`, `as_of` (ISO date/time), `include_history=true`.
Returns `ResolvedFact`: selected assertion, alternatives, optional historical
assertions, authority rank/tier and disclosures. `person.age` derives calendar age
from DOB, including March 1 for leap-day birthdays in non-leap years; it propagates
conflict, unreviewed and privacy metadata and is never stored.

Explicit opt-in integration uses `/unified/search` with `fact_subject`,
`fact_predicate`, optional `fact_item_key`, `fact_as_of`, `fact_include_history`.
It authenticates before fact lookup and returns a top-level `current_state` block
**before** `results`. Without explicit fact parameters, the legacy response is
unchanged, even with the lane enabled. With the flag off, all new routes return
404 and the existing unified API ignores these extra parameters as before.
A fact backend failure is `unavailable`/`partial_lane_unavailable`, not a false
`not_found`. No free-text intent classifier, entity linker, automatic evidence
chunk relabeller, always-on slice, connector, or agent trigger is activated here.

## Resolver contract

`owner_stated` > conversation within the configurable recency window > newest
dated documents/expired conversations > older or unknown-dated evidence > mail.
Ranking uses verified source dates, not file mtimes or ingestion times. Tied
newest documents and unknown-date credible peers disagreeing with dated claims
produce conflicts. Equal-authority contradictory owner facts remain conflicts;
confidence and deterministic ID sorting order presentation, never truth.
Series chooses latest observation first, then authority for same-instant ties.
Static same-source disagreements are not settled by recency.

A newer credible document contradicting an owner fact is returned as a conflict
while retaining the owner's assertion as the lead. Mail cannot overwrite or
refresh it; mail-only output is `unverified_only`. Candidate selections remain
stored candidates and carry `unreviewed`. Unknown source dates/validity and stale
claims are disclosed; ended intervals are exclusive. Reads are SQLite read-only
and never modify lifecycle/status or infer missing transition dates.

Extraction must establish that evidence actually asserts the predicate/subject.
A billing address is not automatically a residence assertion; a service mention
is not ownership evidence. This service cannot infer those distinctions from a
pointer, nor authenticate source dates, alias equivalence, or OCR subject linkage.
Secret-pattern checks apply NFKC normalization and remove Unicode format (`Cf`)
characters before matching; nested payloads, passphrases, secrets/tokens,
PIN/OTP/CVV labels, common localized credential words, long hex/Base32 and
credential formats are rejected. These are deliberately conservative checks:
ordinary phrases such as a company name containing "Credential" can be false
positives. They are not proof that arbitrary secrets or sensitive identifiers
can be detected; card/IBAN classification is not implemented here. Agent-side semantic screening remains required.

Tests contain only invented records and generic references. The packaged JSON
Schema is a separately scrubbed structural specification, not a private design
or migration artifact. No production imports or real evidence are test inputs.

## Implementation housekeeping and non-goals

DDL initialization is guarded per database file identity within a store instance;
normal subsequent writes do not repeat `executescript`. A new store instance
checks/initializes its DB idempotently. The package version stays at the current
release number until the coordinated release process; this development branch
does not publish a release.

`ingest_candidate` remains an internal, synthetic-tested integration hook with no
production caller in this change. Its tombstone suppression lookup currently
scans rows (O(n)); indexing is deferred until a production connector provides a
measured workload. The HMAC salt is stored in the same private DB: suppression
keys avoid raw source text in tombstones but **are not anonymization against a DB
reader**. Low-entropy source/slot guesses can be tested by someone with that DB.
The isolation/token boundary, not that hash, protects private data.

## Retained-input and log boundaries

Credential screening runs before a confirmation opens any transaction and before
candidate ingestion creates/opens the DB. It covers every retained free-text
field, including notes, item keys, source/evidence refs, locators, extractor names
and confirmation message refs; lifecycle saves enforce the same invariant.
Only the schema-validated `content_sha256` fields directly inside provenance and
evidence provenance are exempt from credential heuristics. A similarly named key
inside an arbitrary structured claim is not an exemption.

`document` and `curated_file` refs with a valid relative path shape (rules under *Attest*) use a
path-aware screen instead of the whole-payload pass. Credential keywords,
vendor-prefixed tokens (`ghp_`, `sk-`, `github_pat_`, `xox?-`, `AKIA`), hex and
base32 runs, JWTs and private-key headers are matched against the whole ref as
before. Only the opaque long-string heuristic runs per name word, split on
whitespace, `/` and `.`. A word joined by `_`/`-` is exempt only when every piece
is all digits, all letters, or shorter than 8 characters. Without that
exemption, dated file names such as `2025-03-14_Example_Passport_Scan.pdf`
merge with their folders into one 32+ character "opaque" run. A long mixed
letter+digit piece is still rejected. Refs with an invalid shape, and every
other field (values, item keys, notes, locators, confirmation refs), keep the
full screen.

Fact IDs are permanently reserved across live facts, tombstones and lifecycle
history. A forgotten ID cannot be ingested again even with a different source.
New assertions need fresh IDs; this preserves identity and allows subsequent
forgetting without overwriting prior tombstones.

Private-request access logging classifies decoded query keys and normalized
paths, including percent-encoded fact keys, errors and unauthorized requests.
It logs only an allowlisted route path (or a generic private path for unknown
fact routes), never the query string. Application query logging uses the same
classifier, including fact-marked requests that remain on the legacy search lane.
