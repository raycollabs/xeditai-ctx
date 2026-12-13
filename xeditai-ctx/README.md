# `xeditai-ctx` (`xeditai-ctx`)

Repository and model name: **`xeditai-ctx`**.
- **PyPI:** https://pypi.org/project/xeditai-ctx/ (`pip install xeditai-ctx`)
- **Ollama:** https://ollama.com/xeditai/xeditai-ctx (`ollama run xeditai/xeditai-ctx`)
- **GitHub:** https://github.com/raycollabs/xeditai-ctx
- **HuggingFace:** https://huggingface.co/xeditai/xeditai-ctx
- **HuggingFace GGUF:** https://huggingface.co/xeditai/xeditai-ctx-GGUF
- **Live Demo Space:** https://huggingface.co/spaces/xeditai/xeditai-ctx-demo
- **Blog:** https://xeditai.com/blog/xeditai-ctx-system-one-curator

`xeditai-ctx` is a standalone Python context engine for multi-turn coding agents and a LoRA adapter on Ternary Bonsai 2.5 27B that curates, compacts, and indexes conversation history before a large downstream LLM runs.

## Installation

```bash
pip install xeditai-ctx              # Zero external dependencies (Python 3.11+ stdlib + SQLite)
pip install "xeditai-ctx[pg]"        # PostgreSQL + pgvector backend (psycopg)
pip install "xeditai-ctx[durable]"   # Durable background worker leases & recovery (agencovery)
```

## Core Modules (`v0.2.0`)

- `xeditai_ctx.ports`: Structural storage, vector, embedder, action-index, ontology, and runner protocols.
- `xeditai_ctx.sanitizer`: Prompt-injection line stripping (`sanitize_tool_text`), secret redaction (`redact_secrets`), and data-only notices (`SESSION_NOTICE`, `MEMORY_NOTICE`, `OPINION_NOTICE`).
- `xeditai_ctx.compaction`: `Compactor` with hierarchical fanout-4 tree compaction (`128,000` default token threshold).
- `xeditai_ctx.trajectory` & `xeditai_ctx.actions`: SDLC stage predictor (`design | coding | testing | deployment`) and `ActionLedger` for `< 10 ms` next-prompt fast-path matching.
- `xeditai_ctx.worker`: Async `BackgroundCuratorWorker` and optional `AgencoveryBackgroundRunner` (`[durable]`).
- `xeditai_ctx.memory`, `xeditai_ctx.opinions`, `xeditai_ctx.ontology`: Cross-session memory promotion/search, stage-filtered architecture opinions, and AST/SQL/turn auto-ontology with multi-hop graph traversal and evaluation gating.
- `xeditai_ctx.vault_sync`: Bi-directional Obsidian Markdown + YAML + `[[wikilink]]` sync preserving `human_locked` edits.
- `xeditai_ctx.stores`: `MemoryVectorStore`, `SqliteContextStore` (`SessionStore`), and `PostgresContextStore` (`[pg]`).
- `xeditai_ctx.assembler`, `xeditai_ctx.tools`, `xeditai_ctx.mcp_server`, `xeditai_ctx.proxy`, `xeditai_ctx.cli`: Stable-prefix prompt assembly, MCP server (`AuthScope` RBAC), OpenAI-compatible proxy, and CLI.

## Quickstart

```bash
xeditai-ctx mcp --session-db ctx.db --extended-tools
xeditai-ctx proxy --port 11538 --session-db ctx.db --curator-url http://127.0.0.1:11434 --curator-model xeditai/xeditai-ctx:q4_k_s --dry-run
xeditai-ctx worker --session-db ctx.db --once
xeditai-ctx pre-compact --session-db ctx.db --conversation-id c-1
xeditai-ctx ontology draft --session-db ctx.db --root .
xeditai-ctx vault-sync --session-db ctx.db --vault-dir ./vault
```

## License and Disclaimer

Apache License 2.0. See `LICENSE`.

All tests and benchmarks in this repository were run as documented, and the reported results are genuine for those test conditions.
We provide the software, model weights, and benchmark scripts "as is", without warranty or guarantee of any kind.
Users must evaluate suitability and assume full responsibility for any production use, outputs, or downstream effects.
