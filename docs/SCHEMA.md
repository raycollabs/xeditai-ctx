# xeditai-ctx PostgreSQL Schema (`xeditai_ctx`)

PostgreSQL 16/17 + `pgvector` schema definitions live in [migrations/postgres/](file:///D:/plans/xeditai-ctx-repo/migrations/postgres).

## Migration Files

1. [0001_core_sessions.sql](file:///D:/plans/xeditai-ctx-repo/migrations/postgres/0001_core_sessions.sql)
   - `xeditai_ctx.conversation`: Per-conversation state, active token budget, `covered_turn`/`latest_turn`, `head_revision`, and predicted SDLC stage (`design | coding | testing | deployment`).
   - `xeditai_ctx.turn`: Sanitized turns with `tsv` (`tsvector` GIN index) and `embedding` (`vector(1024)` HNSW index), `is_constraint`, `is_pruned`, and idempotent `external_msg_id`.
   - `xeditai_ctx.summary_node`: Hierarchical fanout-4 tree nodes (`level` 0..8, `first_turn..last_turn`) with JSONB structured body (`goal`, `decisions`, `corrections`, `openQuestions`, `nextAction`, `sourceTurns`, `refs`), `tsv`, and `embedding`.
   - `xeditai_ctx.summary_head`: Revisioned top-level head snapshots used for KV-cache-stable prompt prefixes.

2. [0002_actions_and_memory.sql](file:///D:/plans/xeditai-ctx-repo/migrations/postgres/0002_actions_and_memory.sql)
   - `xeditai_ctx.action_summary`: Summarized action ledger storing `action_summary`, `predicted_next_prompts`, `predicted_next_stage`, `active_refs`, and `prewarmed_bundle` for fast-path matching of incoming prompts.
   - `xeditai_ctx.memory_item`: Cross-conversation promoted findings (`decision`, `constraint`, `bug_fix`, `pattern`, `fact`) with `utility_score`, `recall_count`, `status` (`active | superseded | archived`), `authority_source` (`agent | human`), `external_md_path`, and `external_md_sha256` for bi-directional Obsidian sync.

3. [0003_ontology_and_opinions.sql](file:///D:/plans/xeditai-ctx-repo/migrations/postgres/0003_ontology_and_opinions.sql)
   - `xeditai_ctx.ontology_node`: Auto-drafted and verified project terms (`entity`, `module`, `table`, `api`, `invariant`, `metric`) with structured `expression`, `source_kind`, `physical_refs`, `human_locked`, `authority_source`, `tsv`, and `embedding`.
   - `xeditai_ctx.ontology_edge`: Directed graph edges (`depends_on`, `reads_table`, `enforces`, `supersedes`) supporting `WITH RECURSIVE` multi-hop queries (`graph_related`, `graph_path`, `graph_hubs`).
   - `xeditai_ctx.ontology_conflict`: Reconciliation queue for conflicting term/metric definitions across code, SQL DDL, query logs, and conversations.
   - `xeditai_ctx.architecture_opinion`: Stage-filtered (`applicable_stages`) generic and repository architecture guidance tagged by `topic` and `authority` (`advisory | pinned`).

4. [0004_background_jobs_and_rls.sql](file:///D:/plans/xeditai-ctx-repo/migrations/postgres/0004_background_jobs_and_rls.sql)
   - `xeditai_ctx.background_job`: Default Postgres lease queue (`FOR UPDATE SKIP LOCKED`) when `[durable]` (`agencovery`) is not used.
   - Row Level Security (RLS) policies scoping tenant (`xeditai_ctx.tenant_id`) and principal visibility (`private | team | tenant` via `xeditai_ctx.principal_id`).

## SQLite Parity Notes

`SqliteContextStore` mirrors the same logical entities in local SQLite (using `FTS5` virtual tables when available, JSON text columns, and pure-Python cosine similarity) so unit tests and single-user CLI/MCP installations require zero external services.
