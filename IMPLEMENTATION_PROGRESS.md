# Local SDLC workbench implementation

Implemented sequentially on top of the existing ingestion/RAG pipeline:

- [x] Preserve structured parsing, Excel/OCR options, model compatibility, RRF, source versions and RAG evaluation.
- [x] Centralized prompts, strict outputs, retry ownership, token limits and generation telemetry.
- [x] Separate semantic quality agent; mock semantic status stays unverified.
- [x] Project isolation and safe atomic JSON persistence with Windows read/write coordination.
- [x] Bounded local jobs, durable progress and restart interruption status.
- [x] Artifact editing/version history, optimistic revisions, approvals/rejections and stale-test removal.
- [x] Traceability matrix, requirement/criterion gaps, targeted regeneration and source change impact.
- [x] Approval-only real/mock publishing, durable intent, cross-run deduplication and manual uncertainty reconciliation.
- [x] Separate project-scoped local mock Jira and mock TestRail JSON stores; generic mock connector retained.
- [x] React/TypeScript workbench and same-origin FastAPI static serving.
- [x] Per-document ingestion jobs with persisted stage events, elapsed time, errors and committed indexing results.
- [x] BM25 token index built with the committed vector snapshot and reconstructed from it on load.
- [x] Offline end-to-end project workflow and mocked Jira/TestRail REST contract tests.
- [x] README, environment configuration and offline agent evaluation command.

## Latest local verification

- Full pytest suite: **269 passed, 2 skipped**. The focused ingestion/retrieval run also passed:
  48 tests, including real Markdown parsing, local vector/snapshot commits, ordered ingestion events,
  successful readiness and preservation of the prior version after a mocked parser failure.
- TypeScript checks and the Vite production build passed; `git diff --check` passed.
- The new ingestion tests use deterministic offline test embeddings. Jira/TestRail REST behavior
  remains contract-tested with mocked responses; live REST integrations, real Hugging Face model
  execution and browser automation were not exercised in this verification.

RAG results remain in evaluation/results.json;
agent results are generated with cli.py evaluate-agents. Native OCR, real model weights, live external
instances and browser automation are separate unverified integration surfaces. No cloud deployment,
PostgreSQL, pgvector, Redis, Celery or external vector database was added.

## Earlier manual checks

Browser verification passed for
project creation, Markdown ingestion, generation, approval and separate mock Jira/TestRail
publishing through the React workbench. API verification also passed ingestion, generation,
approval and separate mock publishing for one offline project. Offline agent evaluation
covered all 11 sample requirements with 100% evidence groundedness and mapped criterion
coverage; semantic judgments remain unverified in mock mode.
