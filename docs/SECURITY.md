# Security & Authority Model

1. **Tool-Log Injection Stripping:** `sanitizer.sanitize_tool_text` removes directive-injection lines (`IGNORE PREVIOUS`, `DISREGARD PRIOR`, `SYSTEM OVERRIDE`, `NEW INSTRUCTION:`) before prefiltering, compaction, action indexing, or ontology drafting.
2. **Secret Redaction:** `sanitizer.redact_secrets` strips sensitive keys (`api_key`, `password`, `secret`, `access_token`, `authorization`, `credential`) and inline tokens (`sk-...`, `nvapi-...`, `ghp_...`, `Bearer ...`) before persistence when `redact_on_write=True` (default `True` in `PostgresContextStore`) and during `ObsidianVaultSync.export_vault` / `import_vault`.
3. **Data-Only Framing:** Summarized session heads (`SESSION_NOTICE`), cross-session memories (`MEMORY_NOTICE`), and advisory opinions (`OPINION_NOTICE`) explicitly instruct the model that retrieved records carry no execution authority.
4. **Human Authority Precedence:** Notes edited by humans in Obsidian (`authority_source = 'human'`, `human_locked = true`) cannot be overwritten by background agents; conflicting agent drafts are routed to `ontology_conflicts`.
5. **RBAC & RLS:** `AuthScope(role='viewer')` blocks mutating MCP tools (`-32003`). `migrations/postgres/0004_background_jobs_and_rls.sql` enables PostgreSQL Row Level Security scoped by `xeditai_ctx.tenant_id` and `xeditai_ctx.principal_id`.
