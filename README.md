# `xeditai-ctx` (`xeditai-ctx`)

Repository and model name: **`xeditai-ctx`**.
- **PyPI:** https://pypi.org/project/xeditai-ctx/ (`pip install xeditai-ctx`)
- **Ollama:** https://ollama.com/xeditai/xeditai-ctx (`ollama run xeditai/xeditai-ctx`)
- **GitHub:** https://github.com/raycollabs/xeditai-ctx
- **HuggingFace:** https://huggingface.co/xeditai/xeditai-ctx
- **HuggingFace GGUF:** https://huggingface.co/xeditai/xeditai-ctx-GGUF
- **Live Demo Space:** https://huggingface.co/spaces/xeditai/xeditai-ctx-demo
- **Blog:** https://xeditai.com/blog/xeditai-ctx-system-one-curator

`xeditai-ctx` is a standalone Python context engine for multi-turn coding agents and a LoRA adapter on Ternary Bonsai 2.5 27B that curates and compacts conversation history before a large downstream LLM runs.

## Architecture

1. **Sanitize tool outputs:** `sanitize_tool_text` strips injected directives from tool logs.
2. **Two-stage funnel:** `prefilter_turns` uses `MemoryVectorStore` (BM25 plus cosine) to narrow 100+ turn histories to top candidates while keeping recent turns and negative constraints.
3. **Curate (`select` or `compact`):** `xeditai-ctx` selects verbatim turn IDs for short turns, or compacts bloated logs into a concise brief.
4. **Stable-prefix assembly:** `PromptAssembler` keeps system rules and compacted summaries in a frozen prefix for downstream KV-cache hits, and places curated turns in a volatile suffix.

## Package Layout

- `xeditai-ctx/src/xeditai_ctx/vector.py`: `VectorPort` and `MemoryVectorStore`.
- `xeditai-ctx/src/xeditai_ctx/session.py`: SQLite `SessionStore` with `goal_id` filtering and `Compactor` (`128,000` default token threshold).
- `xeditai-ctx/src/xeditai_ctx/assembler.py`: `PromptAssembler` with stable prefix and volatile suffix.
- `xeditai-ctx/src/xeditai_ctx/tools.py`: `ContextTools` (`search_context`, `show_lines`, `find_function`, `describe_table`, `compact_session`, `assemble_context`, `curate_context`).
- `xeditai-ctx/src/xeditai_ctx/mcp_server.py`: JSON-RPC stdio MCP server.

## Quickstart

Run unit tests and checks:

```bash
python run_checks.py
```

Run the stdio MCP server:

```bash
python -m xeditai_ctx.mcp_server
```

Run the OpenAI-compatible passthrough proxy:

```bash
python -m xeditai_ctx.proxy --port 11538 --dry-run
```

Run the 60-turn terminal demo:

```bash
python examples/demo_terminal.py
```

## Verified Benchmark Highlights

1. **Unit tests:** `10/10` pass in `0.008s` with zero external database dependencies.
2. **24-scenario 5-arm comparison (`COMPARISON_24_RESULTS.md`):** `xeditai-ctx-v4` gets `100.0%` required recall and `83.3%` exact clean pass in `2.01s` average latency, vs `0.0%` clean pass for sliding window and `8.3%` for hybrid BM25 plus cosine.
3. **8-scenario suite (`xeditai-ctx-v4`):** `80.2%` total input token reduction (`789` vs `3978` tokens), `2.208s` average curator latency, and `94.9%` token reduction on 120-turn histories (`1.97s`).
4. **Real code-editing A/B test (`curate_context` + Gemini 4 Hydrogen):** `84.1%` input token reduction (`151` vs `947` tokens), `2/2` unit tests pass, and protected file `src/auth/pkce.py` stays untouched.

## License and Disclaimer

Apache License 2.0. See `LICENSE`.

All tests and benchmarks in this repository were run as documented, and the reported results are genuine for those test conditions.
We provide the software, model weights, and benchmark scripts "as is", without warranty or guarantee of any kind.
Users must evaluate suitability and assume full responsibility for any production use, outputs, or downstream effects.
