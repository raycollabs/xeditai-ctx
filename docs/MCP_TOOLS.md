# MCP Tools & CLI Reference (`v0.2`)

## Core MCP Tools (`tool_list()`)
- `search_context(query, limit=5)` — Ranked keyword search over readable workspace files and policies.
- `show_lines(path, start, end)` — Read up to 200 numbered lines from a readable workspace file (path-traversal refused).
- `find_function(pattern)` — Wildcard (`%`) lookup over indexed SQL/code function signatures.
- `describe_table(name)` — Returns `CREATE TABLE`, `ALTER TABLE`, and privilege lines for an indexed table.
- `compact_session(conversation_id, force=False)` — Compacts uncovered turns when token threshold is exceeded.
- `assemble_context(conversation_id, user_prompt, query=None, limit=5)` — Builds KV-cache-stable `prefix` + `prefixDigest` + volatile `suffix`.
- `curate_context(conversation_id, user_prompt, curator_url=None, top_k=12, keep_recent=2)` — Uses fast-path `ActionLedger` hit when available; otherwise sanitizes, prefilters, and curates.

## Extended MCP Tools (`extended_tools=True` / `--extended-tools`)
- `pre_compact(conversation_id, force=True)` — Distills turns into a hierarchical tree summary and action record prior to host compaction.
- `search_history(query, limit=5, exclude_conversation=None)` — Searches promoted cross-conversation memories and historical turns.
- `get_opinions(query, stage=None, limit=4)` — Retrieves architecture opinions filtered by SDLC stage (`design`, `coding`, `testing`, `deployment`).
- `lookup_ontology(query, status=None, limit=5)` — Searches auto-drafted and verified ontology nodes.
- `graph_related(canonical_name, max_hops=2)` — Multi-hop graph traversal over `ontology_edge`.
- `graph_path(source, target, max_hops=4)` — Shortest path discovery between two ontology nodes.
- `graph_hubs(limit=10)` — Highest-degree hub nodes in the ontology graph.

## RBAC (`AuthScope`)
Pass `--role viewer` (or `AuthScope(role='viewer')`) to restrict MCP clients to read-only tools. Mutating tools (`compact_session`, `pre_compact`) return JSON-RPC `-32003`.

## CLI Subcommands
- `xeditai-ctx mcp [--session-db PATH] [--role viewer|editor|admin] [--extended-tools]`
- `xeditai-ctx proxy [--upstream URL] [--curator-url URL] [--session-db PATH] [--dry-run]`
- `xeditai-ctx worker --session-db PATH [--once]`
- `xeditai-ctx pre-compact --session-db PATH --conversation-id ID`
- `xeditai-ctx ontology [draft|verify|conflicts|eval] ...`
- `xeditai-ctx vault-sync --session-db PATH --vault-dir DIR`
