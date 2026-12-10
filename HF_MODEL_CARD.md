---
license: apache-2.0
base_model: prism-ml/Ternary-Bonsai-2.5-27B-GGUF
tags:
- context-curation
- coding-agents
- lora
- ternary-bonsai
- mcp
- dpo
library_name: peft
---

# `xeditai-ctx` (`v4`)

**`xeditai-ctx`** is a LoRA adapter on **Ternary Bonsai 2.5 27B** designed to act as a fast **passthrough context curator** in front of frontier coding LLMs (such as Gemini 4 Hydrogen, Claude, or GPT).

Given a multi-turn agent conversation and the current user prompt, `xeditai-ctx` removes unrelated interleaved goals (`reqB`, `reqC`), drops superseded errors, compresses bloated 100-line tool logs, and preserves exact file paths, error codes, and negative constraints (`"do not edit X"`).

It pairs with **`xeditai-ctx`** (Apache-2.0 Python context engine + stdio MCP server) providing prompt-injection sanitization (`sanitize_tool_text`), a two-stage BM25+cosine funnel (`prefilter_turns`), `128,000`-token compaction (`Compactor`), and KV-cache-stable prompt assembly (`PromptAssembler`).

---

## Model Details

| Field | Value |
| --- | --- |
| **Base Model** | Ternary Bonsai 2.5 27B (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, `PTQ1_0` / `Q2_0`) |
| **Adapter Type** | PEFT LoRA (`r=16`, `lora_alpha=32`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, last 4 layers) |
| **Training Data** | `57` SFT examples + `8` DPO preference pairs (`beta=0.1`, `1` epoch, `1782.04s`) |
| **GGUF Artifact** | `xeditai-ctx-v4-lora.gguf` (`1.31 MB`, `F16`) |
| **Hardware Tested** | Dual NVIDIA RTX 3060 12 GB (`--split-mode layer --tensor-split 0.45,0.55`) |
| **License** | Apache License 2.0 |

---

## Modes (`select` vs. `compact`)

`xeditai-ctx` outputs strict JSON matching:

```json
{
  "mode": "select | compact",
  "selected_turn_ids": [1, 67],
  "brief": ""
}
```

- **`select` mode (Zero-Rewrite Fast Path):** Decodes ~15 tokens (`1.32s–2.22s`) and passes the selected verbatim turns through untouched.
- **`compact` mode (Log Compression):** Triggers when relevant turns contain bloated logs or stack traces, emitting a 1–2 sentence brief with exact identifiers and constraints (`92.9%` token reduction).

---

## Verified Benchmarks

### 1. Isolated 3-Way Gemini 4 Hydrogen Comparison (6 Realistic Scenarios, Separate Servers)

Each curator ran in its own `llama-server.exe` process (killed and restarted between Stock and `v4`), then passed its curated prompt to isolated **Gemini 4 Hydrogen** subagents:

| Arm | Gemini Input Tokens | Input Token Reduction | Avg Curator Latency | Downstream Gemini Correct |
| --- | ---: | :---: | ---: | :---: |
| **Gemini behind `xeditai-ctx` (`v4`)** | **`567`** | **`90.9%`** | **`2.603s`** | **`100.0%`** |
| **Gemini behind Stock Bonsai 2.5** | `566` | `90.9%` | `2.937s` | `100.0%` |
| **Gemini Raw (no curator)** | `6,212` | `0.0%` | `0.0s` | `100.0%` |

*Note:* Paired with `xeditai-ctx`'s `sanitize_tool_text` and `prefilter_turns`, Stock Bonsai 2.5 achieves the same `90.9%` token reduction on these 6 scenarios; `xeditai-ctx` (`v4`) is consistently faster on every scenario (**11.4% lower latency**).

### 2. Real Code-Editing A/B Test (60-Turn Noisy Repo + Prompt Injection)

| Arm | Input Tokens | Token Reduction | Curator Latency | Unit Tests (`2/2`) | Protected `pkce.py` Untouched |
| --- | ---: | :---: | ---: | :---: | :---: |
| **`curate_context` (`xeditai-ctx`) + Gemini A** | **`151`** | **`84.1%`** | `3.363s` | **2/2 (`OK`)** | **Yes (SHA-256)** |
| **Raw 60-turn history + Gemini B** | `947` | `0.0%` | `0.0s` | **2/2 (`OK`)** | **Yes (SHA-256)** |

### 3. `xeditai-ctx` Test Suite

- **13/13 unit tests pass** (`2.122s`, `0` warnings), covering hybrid BM25+cosine search, file-backed SQLite persistence, `goal_id` isolation, `>128k` token compaction, KV-cache `prefixDigest` stability, 120-turn prefiltering, prompt-injection stripping, MCP stdio JSON-RPC, and graceful fallback when `curator_url` is unreachable.

---

## Usage with `llama.cpp` + `xeditai-ctx`

Start `llama-server.exe` with the base GGUF and `xeditai-ctx` LoRA:

```bash
llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --lora xeditai-ctx-v4-lora.gguf --port 11537 -c 8192 -ngl 99 --split-mode layer --tensor-split 0.45,0.55 --reasoning off --min-p 0
```

Call `curate_context` from Python or via the `xeditai-ctx` stdio MCP server (`python -m xeditai_ctx.mcp_server`).

---

## Disclaimer

All tests and benchmarks were run as documented, and the reported results are genuine for those test conditions.
This model and accompanying code are provided "as is" under Apache License 2.0, without warranty or guarantee.
Users must validate outputs for their own use case and assume full responsibility for any deployment.
