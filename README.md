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

## Architecture (`v0.2.0`)

1. **Sanitize & redact:** `sanitizer.py` strips injected directives (`sanitize_tool_text`) and redacts secrets (`redact_secrets`) before persistence.
2. **Next-prompt fast path & background worker:** `trajectory.py`, `actions.py`, and `worker.py` predict SDLC stage transitions (`design | coding | testing | deployment`), index summarized actions, and warm `PromptAssembler` bundles asynchronously while the model responds (`< 10 ms` fast-path hit on matching follow-ups). Optional `[durable]` extra delegates worker leases, retries, and checkpoints to `agencovery`.
3. **128k hierarchical tree compaction:** `compaction.py` runs fanout-4 tree merges preserving constraints, `refs`, and data-only framing (`SESSION_NOTICE`).
4. **Cross-session memory, opinions & auto-ontology:** `memory.py` promotes and searches findings across conversations, `opinions.py` retrieves stage-filtered architecture guidance, and `ontology.py` drafts Python AST / SQL DDL / conversation graphs with conflict detection, multi-hop traversal, and an evaluation gate.
5. **Pluggable stores & Obsidian sync:** Zero-dependency `SqliteContextStore` by default, optional `PostgresContextStore` (`[pg]`, `pgvector` HNSW + `tsvector` + RLS), and bi-directional `ObsidianVaultSync` respecting `human_locked` edits.

See [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SCHEMA.md](docs/SCHEMA.md), [MCP_TOOLS.md](docs/MCP_TOOLS.md), [SECURITY.md](docs/SECURITY.md), and [BENCHMARKS.md](docs/BENCHMARKS.md).

## Installation & Optional Extras

```bash
pip install xeditai-ctx              # Zero external dependencies (Python 3.11+ stdlib + SQLite)
pip install "xeditai-ctx[pg]"        # PostgreSQL + pgvector backend (psycopg)
pip install "xeditai-ctx[durable]"   # Durable background worker leases & recovery (agencovery)
```

## Quickstart

Run unit tests and checks:

```bash
python run_checks.py
```

Run the stdio MCP server (with optional read-only RBAC and extended graph/history tools):

```bash
xeditai-ctx mcp --session-db ctx.db --role editor --extended-tools
```

Run the OpenAI-compatible passthrough proxy (with Ollama or `llama-server` curator):

```bash
xeditai-ctx proxy --port 11538 --session-db ctx.db --curator-url http://127.0.0.1:11434 --curator-model xeditai/xeditai-ctx:q4_k_s --dry-run
```

Run background curation worker, `pre-compact` hook, auto-ontology CLI, or Obsidian sync:

```bash
xeditai-ctx worker --session-db ctx.db --once
xeditai-ctx pre-compact --session-db ctx.db --conversation-id c-1
xeditai-ctx ontology draft --session-db ctx.db --root .
xeditai-ctx vault-sync --session-db ctx.db --vault-dir ./vault
```

Run the 60-turn terminal demo:

```bash
python examples/demo_terminal.py
```

## Verified Benchmark Highlights

1. **Unit & security suite (`v0.2.0`):** `36/36` offline tests pass (`1` live Postgres test skip-guarded when `XEDITAI_CTX_TEST_PG_DSN` is unset); `ruff` and `mypy` pass cleanly across all 22 source files.
2. **Live GPU proxy + fast-path (`v0.2.0`):** `2.46s` GPU curator turn followed by `5.51 ms` `ActionLedger` fast-path hit on matching follow-up turn.
3. **24-scenario 5-arm comparison (`COMPARISON_24_RESULTS.md`):** `xeditai-ctx-v4` gets `100.0%` required recall and `83.3%` exact clean pass in `1.76s–2.01s` average latency, vs `0.0%` clean pass for sliding window and `8.3%` for hybrid BM25 plus cosine.
4. **8-scenario suite (`xeditai-ctx-v4`):** `80.2%–80.4%` total input token reduction (`781–789` vs `3978` tokens), `2.21s–2.36s` average curator latency, and `94.9%` token reduction on 120-turn histories (`1.97s–2.00s`).
5. **Real code-editing A/B test (`curate_context` + Gemini 4 Hydrogen):** `84.1%` input token reduction (`151` vs `947` tokens), `2/2` unit tests pass, and protected file `src/auth/pkce.py` stays untouched.

## License and Disclaimer

Apache License 2.0. See `LICENSE`.

All tests and benchmarks in this repository were run as documented, and the reported results are genuine for those test conditions.
We provide the software, model weights, and benchmark scripts "as is", without warranty or guarantee of any kind.
Users must evaluate suitability and assume full responsibility for any production use, outputs, or downstream effects.
