# xeditai-ctx v0.2 Architecture

## Design Goals

1. **Zero-dependency core:** `pip install xeditai-ctx` runs with Python 3.11+ standard library and SQLite. Optional extras add PostgreSQL + `pgvector` (`[pg]`) and durable background recovery via `agencovery` (`[durable]`).
2. **Non-blocking background curation:** Expensive pruning, hierarchical tree compaction, SDLC stage prediction, action indexing, ontology drafting, and cross-session memory promotion run asynchronously while the model streams or right after turn append.
3. **Next-prompt fast path:** Incoming prompts match against indexed `action_summary` records (`predicted_next_prompts`, `action_summary`) to reuse pre-warmed `PromptAssembler` bundles and KV-cache-stable prefixes.
4. **Cross-conversation memory + auto-ontology:** High-value decisions, constraints, and bug fixes are promoted across conversations; project ontology nodes (`entity`, `module`, `table`, `api`, `invariant`, `metric`) are auto-drafted, checked against evaluation gates, and reconciled with human edits.
5. **Security & authority boundaries:** Tool outputs and secrets are sanitized before storage (`sanitizer.py`), and retrieved summaries/memories/opinions carry explicit data-only framing (`SESSION_NOTICE`, `MEMORY_NOTICE`, `OPINION_NOTICE`). Human-authored Markdown edits (`authority_source = 'human'`, `human_locked = true`) are never overwritten by background agents.

## Module Map

```text
xeditai_ctx/
├── ports.py            # Structural Protocols (SessionPort, VectorPort, ActionIndexPort, OntologyPort, BackgroundRunnerPort, EmbedderPort)
├── sanitizer.py        # Injection-line stripping, secret redaction, data-only framing notices
├── compaction.py       # Hierarchical fanout-4 tree compaction (128k+ lossless-ref summaries)
├── stores/
│   ├── memory.py       # In-memory hybrid BM25 + cosine vector store
│   ├── sqlite.py       # Zero-dep SQLite + FTS5 store (conversations, turns, tree nodes, summaries)
│   └── postgres.py     # [pg] PostgreSQL + pgvector HNSW + tsvector + RLS store (Phase 4)
├── trajectory.py       # [Phase 2] SDLC stage predictor (design | coding | testing | deployment)
├── actions.py          # [Phase 2] Summarized-Action ledger & next-prompt matcher
├── worker.py           # [Phase 2] Background runner (in-process default + [durable] agencovery adapter)
├── memory.py           # [Phase 3] Cross-conversation search & promotion
├── ontology.py         # [Phase 3] Auto-drafted ontology graph, conflict queue, eval gate
├── opinions.py         # [Phase 3] Stage-aware generic & project architecture opinions
├── vault_sync.py       # [Phase 4] Bi-directional Obsidian Markdown + YAML + [[wikilink]] sync
├── assembler.py        # KV-cache-stable PromptAssembler (prefix + prefixDigest + suffix)
├── tools.py            # ContextTools + prefilter_turns
├── mcp_server.py       # JSON-RPC 2.0 MCP server
├── proxy.py            # OpenAI-compatible HTTP curation proxy
└── cli.py              # CLI entrypoint
```

## Request vs. Background Flow

```text
Incoming Prompt ──► ActionLedger.match_next_prompt()
                       ├── Hit  ──► Pre-warmed PromptAssembler bundle (<10 ms)
                       └── Miss ──► prefilter_turns + latest SummaryHead + recent turns
                                          │
                                          ▼
                               Upstream Model Response
                                          │ (non-blocking enqueue)
                                          ▼
                      Background Pipeline (worker.py / agencovery)
                        1. trajectory.predict_stage()
                        2. actions.index_action() + warm bundle
                        3. compaction.compact_tree() if > budget
                        4. ontology.draft() + opinions.prefetch() + memory.promote()
```

## Optional `agencovery` Integration (`[durable]`)

When `agencovery` is installed, `xeditai_ctx.worker` delegates lease heartbeats (`LeaseKeeper`), generation fencing (`STALE_GENERATION`), idempotent step memos (`EffectRunner`), exact-key model caching (`ModelCache`), hung-worker detection (`check_liveness`), and crash recovery (`recover`) to `agencovery` instead of duplicating custom lock/retry state machines.
