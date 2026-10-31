# Prakalp Setu Project Instructions

These project-specific instructions supplement the global Codex instructions. The
global Git, sandbox, external-service, and destructive-operation restrictions
remain fully applicable.

## Workflow

1. Maintain a prioritized issue list in the conversation before beginning fixes.
   Do not create separate issue, plan, progress, summary, or changelog files unless
   the user explicitly requests that exact file.
2. Work on the user-selected issue and complete its related in-scope changes,
   tests, and verification without repeatedly requesting confirmation.
3. Ask the user only when requirements are materially ambiguous, work is blocked,
   a new scope is required, or an operation needs explicit authorization.
4. Before implementation, inspect the current branch and working-tree status using
   read-only Git commands. Preserve all existing user changes.
5. Never perform Git write operations. Recommend staging and commit commands to the
   user after verified implementation, but do not execute them.
6. Never delete files or directories or perform destructive cleanup. Identify any
   required deletion and provide the exact command for the user to run.
7. Do not create unnecessary files, documentation, abstractions, dependencies, or
   unrelated refactors.
8. After fixes affecting runtime behavior, run the application and use Playwright
   to verify the affected flow in the browser, including refresh and session recovery when
   relevant. Use isolated browser profiles and test data. Report what was actually
   checked and any blocked verification; unit tests alone are not browser verification.

## Security and Privacy

1. Never expose, print, copy, or commit secrets from `.env`, Firebase credentials,
   API keys, tokens, or other sensitive files.
2. Keep all work inside the authorized workspace. Do not request elevated access
   or bypass sandbox restrictions.
3. Do not use interactive browser automation, deploy, publish, or modify remote
   resources without explicit authorization.
4. Treat welfare profiles, conversations, audio, and eligibility attributes as
   sensitive data. Apply consent, minimization, authorization, retention, and
   redaction controls whenever those areas are changed.

## Project Priorities

1. Fix correctness and trust foundations before adding autonomous behavior:
   ingestion schema, index integrity, source provenance, retrieval quality,
   citations, durable state, authentication, and privacy.
2. Use bounded, typed orchestration. Prefer deterministic code for eligibility
   rules, access control, validation, and policy enforcement.
3. Keep agent tools read-only initially. Any future side effect must be narrowly
   scoped, validated server-side, idempotent, and explicitly approved by the user.
4. Never present inferred eligibility as an official decision. Ground scheme,
   benefit, document, deadline, and eligibility claims in verified source evidence.
5. Preserve the one-question-at-a-time experience and all supported languages.

## Implementation and Verification

1. Preserve existing behavior unless the selected issue requires a change.
2. Prefer existing dependencies and established project conventions. Do not install
   global packages or add dependencies without a demonstrated need.
3. Add typed validation, bounded inputs, explicit errors, timeouts, and async-safe
   integrations where relevant.
4. Add or update focused tests for every fix. Run applicable tests, linting, type
   checks, builds, and agent evaluations, and report only commands actually run.
5. Do not add incomplete placeholders, unnecessary TODOs, or emojis to source code.
6. Finish each task with one concise report covering changes, files, verification,
   unresolved limitations, and a suggested Git commit checkpoint.
