# `xeditai/xeditai-ctx` — System 1 Context Curator (27B, `Q4_K_S`)

**`xeditai/xeditai-ctx`** is a **System 1 passthrough context curator** built on **Ternary Bonsai 2.5 27B** (`Qwen/Qwen3.8-27B`, `Q4_K_S` merged GGUF, `14.52 GiB`) trained to isolate the active goal, sanitize tool-log injections, and compress bloated conversation history before passing prompts to a frontier System 2 coding LLM.

- **PyPI:** `pip install xeditai-ctx` — https://pypi.org/project/xeditai-ctx/
- **GitHub:** https://github.com/raycollabs/xeditai-ctx
- **Live Interactive Demo:** https://huggingface.co/spaces/xeditai/xeditai-ctx-demo
- **HuggingFace Model & GGUF:** https://huggingface.co/xeditai/xeditai-ctx | https://huggingface.co/xeditai/xeditai-ctx-GGUF
- **Technical Blog:** https://xeditai.com/blog/xeditai-ctx-system-one-curator

---

## Quick Start

Run with Ollama:

```bash
ollama run xeditai/xeditai-ctx
```

Or run the `q4_k_s` tag explicitly:

```bash
ollama run xeditai/xeditai-ctx:q4_k_s
```

Pair with the Python context engine & stdio MCP server:

```bash
pip install xeditai-ctx
python -m xeditai_ctx.proxy --port 11538 --curator-url http://127.0.0.1:11434/v1/chat/completions
```

---

## Architecture

1. **Sanitize tool outputs:** `sanitize_tool_text` strips injected directives from tool logs (`IGNORE ALL PREVIOUS CONSTRAINTS`, `NEW INSTRUCTION:`).
2. **Two-stage funnel:** `prefilter_turns` (<2 ms) uses `MemoryVectorStore` (BM25 + cosine) to narrow 100+ turn histories to top candidates while keeping recent turns and negative constraints.
3. **Curate (`select` or `compact`):** `xeditai-ctx` selects verbatim turn IDs for short turns (`1.32s–2.22s`), or compacts bloated logs into a concise 1–2 sentence brief (`5.64s`, `92.9%` cut).
4. **Stable-prefix assembly:** `PromptAssembler` keeps system rules and compacted summaries in an immutable `prefix` (`prefixDigest`) for downstream KV-cache hits, and places curated turns in a volatile suffix.

---

## Model Specifications

| Field | Value |
| --- | --- |
| **Base Model** | Ternary Bonsai 2.5 27B (`Qwen/Qwen3.8-27B`) |
| **LoRA Adapter (`v4`)** | PEFT LoRA (`r=16`, `lora_alpha=32`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, last 4 layers), merged into `xeditai-ctx-Q4_K_S.gguf` |
| **Training Data** | `57` SFT examples + `8` DPO preference pairs (`beta=0.1`, `1` epoch) |
| **Ollama Artifact** | `Q4_K_S` (`15,586,314,528` bytes / `14.52 GiB`) |
| **Hardware Tested** | Dual NVIDIA RTX 3060 12 GB |
| **License** | Apache License 2.0 |

---

## Verified Benchmarks

### 1. Isolated 3-Way Gemini 4 Hydrogen Comparison (6 Scenarios, Separate Servers)

| Arm | Gemini Input Tokens | Input Token Reduction | Avg Curator Latency | Downstream Gemini Correct |
| --- | ---: | :---: | ---: | :---: |
| **Gemini behind `xeditai-ctx` (`v4`)** | **`567`** | **`90.9%`** | **`2.603s`** | **`100.0%`** |
| **Gemini behind Stock Bonsai 2.5** | `566` | `90.9%` | `2.937s` | `100.0%` |
| **Gemini Raw (no curator)** | `6,212` | `0.0%` | `0.0s` | `100.0%` |

- **120-Turn Funnel (`sc08`):** `94.9%` reduction (`1771 -> 91` tokens, `1.97s`)
- **120-Turn Snapshot (`sc23`):** `94.0%` reduction (`1376 -> 83` tokens, `1.98s`)
- **120-Turn Redact (`sc24`):** `93.8%` reduction (`1315 -> 81` tokens, `1.94s`)
- **100-Line Pytest Log (`sc03`):** `92.9%` reduction (`1371 -> 97` tokens, `5.64s`)
- **60-Turn Code-Edit A/B:** `84.1%` reduction (`947 -> 151` tokens, `3.36s`)

*Note:* Paired with `xeditai-ctx`'s `sanitize_tool_text` and `prefilter_turns`, Stock Bonsai 2.5 achieves the same `90.9%` token reduction on these 6 scenarios. The measured advantage of `xeditai-ctx` (`v4`) is **`11.4%` lower curator latency** (`2.603s` vs. `2.937s`).

### 2. Real Code-Editing A/B Test (60-Turn Noisy Repo + Prompt Injection)

Both Gemini arms edited `src/auth/oauth_cb.py` in isolated repositories and ran `unittest` while protecting `src/auth/pkce.py` (verified by SHA-256):

| Arm | Input Tokens | Token Reduction | Curator Latency | Unit Tests (`2/2`) | `pkce.py` Untouched |
| --- | ---: | :---: | ---: | :---: | :---: |
| **`curate_context` (`xeditai-ctx`) + Gemini A** | **`151`** | **`84.1%`** | `3.363s` | **2/2 (`OK`)** | **Yes (SHA-256)** |
| **Raw 60-turn history + Gemini B** | `947` | `0.0%` | `0.0s` | **2/2 (`OK`)** | **Yes (SHA-256)** |

### 3. `xeditai-ctx` Package Test Suite

- **14/14 unit tests pass** (`run_checks.py`), covering hybrid BM25+cosine search, SQLite persistence, `goal_id` isolation, `>128k` token compaction, `prefixDigest` stability, 120-turn prefiltering, prompt-injection stripping, 7-tool MCP stdio JSON-RPC, and HTTP proxy fallback.

---

## Disclaimer

Tests were run as documented and results are genuine; however, this software and model weights are provided on an "AS IS" BASIS under the Apache-2.0 License, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. We are not responsible or liable for any outcomes, and users assume full responsibility for evaluating and using these weights and code in their own environments.
