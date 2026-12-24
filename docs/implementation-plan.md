# Prakalp Setu Architecture and Implementation Plan

| Field | Value |
| --- | --- |
| Status | Implemented locally; production configuration and official-source enrichment remain |
| Last updated | 2026-12-24 |
| Scope | Reliability, security, retrieval, multilingual UX, and bounded agentic orchestration |

## 1. Purpose

This document defines the target architecture and ordered implementation plan for
turning the current prototype into a trustworthy production service for discovering
Indian government welfare schemes.

The implementation must:

- ground scheme claims in versioned source evidence;
- treat eligibility as an explainable assessment, not an official decision;
- support all configured languages without weakening retrieval quality;
- protect conversation, profile, and audio data;
- use deterministic code for policy, access control, and eligibility rules wherever
  possible;
- keep LLM workflows bounded, observable, and read-only until action-taking is
  explicitly approved.

## 2. Non-goals

- Autonomous submission of government applications.
- Handling OTPs, CAPTCHAs, signatures, or payments on behalf of a user.
- Claiming that Prakalp Setu makes an official eligibility decision.
- A free-form swarm of agents with shared unrestricted tools.
- Replacing an existing data store or index destructively during migration.

## 3. Original architecture and principal gaps

This section describes the prototype before the work began. The README shows the
current flow.

```mermaid
flowchart LR
    U[Citizen] --> UI[React client]
    UI -->|POST /chat| API[FastAPI application]
    UI -->|POST /transcribe| API
    API --> AGENT[LangChain create_agent]
    AGENT --> LLM[Groq LLM]
    AGENT --> RET[Single Chroma retriever tool]
    RET --> IDX[(Local Chroma index)]
    API --> STT[Sarvam speech-to-text]
    AGENT --> MEM[In-process MemorySaver]
    API --> CHAT[(SQLite chat store)]
```

The main gaps are:

- the current index builder reads field names that do not exist in the source data;
- the index lacks scheme names, descriptions, benefits, useful metadata, provenance,
  and freshness information;
- language selection is sent by the client but ignored by the chat request model;
- conversation IDs are predictable and are not bound to an owner;
- active graph state is held only in process memory;
- external HTTP operations can block async request handling;
- streaming is unstructured plain text and cannot safely carry citations or workflow
  state;
- privacy, retention, observability, automated testing, and production configuration
  are incomplete.

## 4. Target system architecture

```mermaid
flowchart TB
    subgraph Client[Client applications]
        WEB[React web client]
        VOICE[Voice capture and transcript review]
        CARDS[Evidence-based scheme cards and checklist]
        WEB --- VOICE
        WEB --- CARDS
    end

    subgraph Edge[API and trust boundary]
        SESSION[Authenticated or signed anonymous session]
        VALIDATE[Request validation and privacy consent]
        LIMITS[Distributed rate, size, token, and time budgets]
        STREAM[Typed SSE response stream]
    end

    subgraph Runtime[Conversation runtime]
        ORCH[Bounded LangGraph orchestrator]
        PROFILE[Profile fact extractor]
        QUESTION[Next-question selector]
        SEARCH[Scheme query service]
        RULES[Deterministic eligibility engine]
        VERIFY[Evidence and freshness verifier]
        RESPOND[Plain-language response composer]

        ORCH --> PROFILE
        PROFILE --> QUESTION
        QUESTION --> SEARCH
        SEARCH --> RULES
        RULES --> VERIFY
        VERIFY --> RESPOND
    end

    subgraph Data[Versioned application data]
        SCHEMES[(Canonical scheme store)]
        LEXICAL[(Lexical search index)]
        VECTOR[(Vector search index)]
        CHECKPOINT[(Durable graph checkpoints)]
        MESSAGES[(Per-turn message store)]
        AUDIT[(Redacted audit and trace store)]
    end

    subgraph Providers[External providers]
        MODEL[LLM provider]
        SPEECH[Speech provider]
        SOURCES[Approved official scheme sources]
    end

    Client --> SESSION
    SESSION --> VALIDATE --> LIMITS --> ORCH
    RESPOND --> STREAM --> Client
    PROFILE <--> CHECKPOINT
    ORCH <--> MESSAGES
    ORCH --> AUDIT
    PROFILE --> MODEL
    RESPOND --> MODEL
    VOICE --> SPEECH
    SEARCH --> LEXICAL
    SEARCH --> VECTOR
    SEARCH --> SCHEMES
    VERIFY --> SCHEMES
    SOURCES --> SCHEMES
```

### Architectural boundaries

1. The API authenticates or signs the session before a conversation ID can be used.
2. The orchestrator never receives unrestricted database, network, or filesystem
   access.
3. Retrieval returns structured evidence objects, not instructions for the model.
4. Eligibility decisions are evaluated criterion by criterion using normalized
   rules. Ambiguous criteria remain `unknown` and are never silently inferred.
5. Only the final response node can emit user-visible text tokens.
6. Side-effecting tools are outside the initial scope and require a human approval
   boundary if introduced later.

## 5. Online orchestration flow

```mermaid
flowchart TD
    START([Request]) --> GUARD[Validate session, consent, locale, and limits]
    GUARD --> INTENT{Intent}

    INTENT -->|Scheme discovery| EXTRACT[Extract explicit profile facts]
    INTENT -->|Explain a scheme| SEARCH[Retrieve scheme evidence]
    INTENT -->|Application help| LOAD[Load selected scheme and saved checklist]
    INTENT -->|Out of scope| SAFE[Return bounded guidance]

    EXTRACT --> MISSING{Required fact missing?}
    MISSING -->|Yes| ASK[Ask one highest-value question]
    ASK --> END([Checkpoint and wait])
    MISSING -->|No| SEARCH

    SEARCH --> FILTER[Apply state, category, and profile filters]
    FILTER --> RERANK[Hybrid retrieval and reranking]
    RERANK --> EVAL[Evaluate criteria deterministically]
    EVAL --> VERIFY[Verify claims, sources, and freshness]
    VERIFY --> CONF{Evidence sufficient?}
    CONF -->|No| UNCERTAIN[Explain uncertainty or request one fact]
    CONF -->|Yes| COMPOSE[Compose simple localized answer]
    LOAD --> COMPOSE
    SAFE --> COMPLETE([Persist turn and finish])
    UNCERTAIN --> COMPLETE
    COMPOSE --> COMPLETE
```

### Typed graph state

The graph state should contain only serializable, validated fields:

- `conversation_id`, `owner_id`, `run_id`, and `locale`;
- consent and retention choices;
- explicit profile facts with source turn, confidence, and verification status;
- current intent and selected scheme ID;
- candidate scheme IDs and retrieval scores;
- per-criterion results: `met`, `not_met`, or `unknown`;
- missing fact selected for the next question;
- evidence references and source freshness;
- token, tool-call, step, and time budgets;
- safe error and retry state.

## 6. Scheme content pipeline

Official-source maintenance is a separate workflow from the citizen-facing request
path. Publication remains human-reviewed.

```mermaid
flowchart LR
    SOURCE[Approved official source] --> FETCH[Fetch versioned snapshot]
    FETCH --> EXTRACT[Extract normalized fields]
    EXTRACT --> NORMALIZE[Normalize text, entities, links, and rules]
    NORMALIZE --> VALIDATE[Schema, duplicate, link, and contradiction checks]
    VALIDATE --> DIFF[Diff against published version]
    DIFF --> REVIEW{Human review}
    REVIEW -->|Reject| HOLD[Hold with audit reason]
    REVIEW -->|Approve| STORE[(Versioned canonical store)]
    STORE --> BUILD[Build versioned lexical and vector indexes]
    BUILD --> CANARY[Run retrieval and grounding canaries]
    CANARY -->|Pass| ACTIVATE[Atomically select new index version]
    CANARY -->|Fail| HOLD
```

No existing source file or index is deleted automatically. Superseded versions can
be reported for user-managed cleanup after the replacement has been verified.

## 7. Core data contracts

### Scheme record

Each canonical scheme record should include:

- stable `scheme_id`, slug, name, ministry, categories, tags, and applicable states;
- description, normalized eligibility rules, exclusions, benefits, application
  steps, document requirements, and FAQs;
- official `source_url`, source type, publication status, and content hash;
- `effective_from`, optional `effective_until`, and `last_verified_at`;
- schema version and record version;
- validation state and reviewer metadata.

### Retrieval evidence

Every retrieved section should include:

- scheme ID and section ID;
- section type and exact supporting text;
- canonical source URL and last verification date;
- lexical, vector, and reranker scores;
- active/inactive status and applicable state metadata.

### Streaming events

Replace the plain-text stream with typed events:

- `status`: safe user-facing workflow progress;
- `token`: final response text only;
- `sources`: structured citations and freshness metadata;
- `result`: eligibility assessment or checklist payload;
- `error`: recoverable, localized error information;
- `done`: run ID, persistence status, and completion metadata.

## 8. Security and privacy controls

- Generate opaque conversation IDs on the server and bind them to an authenticated
  user or signed anonymous session.
- Authorize every conversation read, write, resume, and delete request.
- Validate message length, locale, identifiers, upload MIME type, byte size, and
  audio duration before calling providers.
- Keep provider credentials server-side and use least-privilege service identities.
- Treat user prompts, retrieved content, model output, and subgraph output as
  untrusted data.
- Use explicit tool allowlists, structured arguments, egress allowlists, timeouts,
  step limits, and idempotency keys.
- Do not log raw audio or unredacted sensitive profile fields.
- Require informed consent before persistent profile storage and expose retention,
  export, and user-controlled deletion behavior.
- Require explicit confirmation immediately before any future external side effect.

## 9. Proposed code organization

The current modules should be separated incrementally as each issue is implemented;
this is not a big-bang rewrite. Existing entry points remain functional until their
replacement path is verified.

```text
backend/
  app/
    api/                 # FastAPI routes, request models, and SSE contracts
    core/                # Typed settings, security, logging, and shared errors
    domain/              # Scheme, profile, evidence, and eligibility models
    services/            # Retrieval, eligibility, conversation, and privacy logic
    workflows/           # Typed LangGraph state, nodes, and routing
    integrations/        # Groq, Sarvam, and search adapters
  tests/
    unit/
    integration/
    evaluations/

frontend/src/
  api/                   # Chat and transcription clients
  components/            # Reusable accessible presentation components
  config/                # Environment and locale configuration
  features/chat/         # Session state, messages, streaming, and scheme cards
  features/voice/        # Recording, transcript review, and speech output
  hooks/                 # Focused lifecycle and transport hooks
  i18n/                  # Locale registry and translated UI messages
  test/                  # Shared frontend test utilities
```

Dependency direction is inward: API routes and provider adapters depend on domain
interfaces; domain rules do not import FastAPI, LangGraph, Firebase, or frontend
concerns. UI components receive serializable data and do not contain transport or
persistence logic.

## 10. Ordered issue plan

Tests are added with every issue. `QUAL-001` establishes the final consolidated CI
gate; it does not defer testing until the end.

| Order | ID | Outcome | Dependencies | Acceptance criteria |
| ---: | --- | --- | --- | --- |
| 0 | GOV-001 | Standard project instructions | None | Root file is exactly `AGENTS.md`; global restrictions remain in force; no unrelated files are changed. |
| 1 | RAG-001 | Correct and validate index construction | GOV-001 | Correct source fields are used; required blank content fails validation; stable document IDs and versioned output make repeated builds idempotent; the current index is preserved. |
| 2 | DATA-001 | Establish trustworthy canonical scheme data | RAG-001 | Duplicate IDs and names are reported and resolved explicitly; HTML entities are normalized; provenance, status, and verification fields are validated; sources are never fabricated. |
| 3 | SEC-001 | Protect sessions and conversations | GOV-001 | IDs are server-generated and owner-bound; cross-session access fails; allowed origins are configured explicitly; secrets and sensitive fields are not logged. |
| 4 | IO-001 | Make provider I/O bounded and async-safe | GOV-001 | Network calls have async clients and deadlines; audio type and size limits are enforced; upstream failures return controlled errors. |
| 5 | RET-001 | Add reliable multilingual retrieval | RAG-001, DATA-001 | Section chunks, state/category filters, hybrid retrieval, reranking, and low-confidence rejection pass the agreed retrieval evaluation set. |
| 6 | API-001 | Enforce a strict multilingual API contract | RET-001 | Supported locales work end to end; unsupported values fail safely; the selected language controls normalization, retrieval, response, and speech. |
| 7 | MEM-001 | Persist graph and message state safely | SEC-001 | State survives restart; turns are owner-isolated, ordered, and idempotent; concurrent calls cannot corrupt a thread. |
| 8 | PRIV-001 | Add lifecycle controls for sensitive data | SEC-001, MEM-001 | Consent, minimization, redaction, configurable retention, export, and user-operated deletion behavior are covered by tests. |
| 9 | UX-001 | Improve chat, voice, and evidence presentation | API-001, RET-001 | API URL is configurable; transcript is reviewable; recording MIME type is correct; cancel/retry works; scheme cards show evidence and freshness. |
| 10 | QUAL-001 | Establish consolidated quality gates | All foundation issues | Frontend lint/build, backend tests, integration tests, retrieval evaluations, and security regression tests run in CI. |
| 11 | AGENT-001 | Introduce bounded read-only orchestration | RET-001, API-001, SEC-001, MEM-001 | Typed state, deterministic routing and fallbacks, tool allowlist, budgets, checkpoints, and traceable node outputs are verified. |
| 12 | AGENT-002 | Deliver explainable eligibility navigation | AGENT-001, DATA-001 | The graph asks one highest-value missing question and returns likely, possible, unknown, or unlikely with criterion-level evidence. |
| 13 | AGENT-003 | Deliver resumable application assistance | AGENT-002, PRIV-001 | Personalized checklist and progress state work without autonomous submission, OTP, CAPTCHA, payment, or unapproved uploads. |
| 14 | AGENT-004 | Add reviewed source-change monitoring | DATA-001, AGENT-001 | Changes are detected and diffed; publication and index activation require human review; decisions are auditable. |

## 11. Verification strategy

### Unit and contract tests

- scheme schema, normalization, duplicate detection, and stable chunk IDs;
- eligibility rule evaluation, including unknown and contradictory facts;
- API validation, authorization, locale handling, budgets, and error mapping;
- graph routing, checkpoint recovery, recursion limits, and tool authorization;
- frontend chat state, stream event handling, recording, and transcript review.

### Integration tests

- FastAPI with mocked model, speech, and retrieval providers;
- streaming completion, disconnect, cancellation, retry, and idempotency;
- conversation isolation and restart recovery;
- versioned index build, canary evaluation, and non-destructive activation.

### Evaluation suites

- multilingual retrieval Recall@10 and mean reciprocal rank;
- eligibility false-positive rate, with false positives treated as the highest-risk
  error;
- citation coverage, claim support, and source freshness;
- one-question behavior and reading-level compliance;
- speech-to-text word error rate by supported language;
- latency, token usage, tool calls, and cost per completed task;
- prompt-injection, cross-session access, and excessive-agency regressions.

## 12. Rollout strategy

1. Build and validate corrected data and index versions without replacing the
   existing index.
2. Add observability and establish baseline retrieval and response evaluations.
3. Run the new retrieval path in shadow mode and compare it with the current path.
4. Enable read-only orchestration for an internal cohort behind a feature flag.
5. Expand gradually only when quality, privacy, latency, and cost thresholds pass.
6. Keep application assistance non-transactional until explicit action policies and
   human approval controls are implemented and reviewed.

Rollback selects the previously verified index and workflow version; it does not
delete the failed version automatically.

## 13. Implementation status

The local implementation now covers `GOV-001`, `RAG-001`, the local validation
portion of `DATA-001`, and `SEC-001` through `AGENT-004`. Automated checks cover
the backend contracts and workflows, retrieval and security regressions, frontend
lint/build, and dependency consistency. The validated local index is
`scheme_db_versions/v2-7b3e31192a7481eb`, containing 39,637 section documents;
its canonical artifact hash and deterministic reuse check pass.

The 2026-10-31 audit found and fixed several gaps in that status, and
[audit-report.md](audit-report.md) lists them. Measured quality is recorded in
[evaluation-results.md](evaluation-results.md).

Production rollout remains intentionally gated by the following external inputs:

- the canonical records need reviewed official URLs and verification dates before
  source claims can be treated as verified;
- production must provide a durable `SESSION_SIGNING_KEY`, explicit frontend CORS
  origins, and the selected versioned `SCHEME_DB_PATH`;
- source snapshots must be supplied from approved official domains, reviewed by a
  human, built into verified artifacts, and pass canaries before activation is
  recorded;
- deployment and runtime index selection remain user-controlled operations.
