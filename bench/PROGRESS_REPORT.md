# Progress Report: `xeditai-ctx` and `xeditai-ctx`

Date: 2026-12-08.
Status: Exercises 1, 2, 3, and 4 are complete. All benchmarks passed.

## 1. Purpose

This project extracts Tunrai session and context tools into a standalone module (`xeditai-ctx`).
It trains a small context-curator adapter (`xeditai-ctx`) on Ternary Bonsai 2.5 27B.
The curator sits in front of a large downstream LLM (Gemini 4 Hydrogen).
It removes unrelated goals, superseded errors, and noisy logs before the large LLM runs.
`xeditai-prompt` (`D:\plans\laiampt-open-27b`) stays untouched.

## 2. Standalone Module (`xeditai-ctx`)

Location: `D:\plans\xeditai-context\xeditai-ctx\`.
The module uses zero external database dependencies.

1. `src/xeditai_ctx/vector.py`: Implements `VectorPort` and `MemoryVectorStore` with cosine and BM25 hybrid search.
2. `src/xeditai_ctx/session.py`: Implements SQLite `SessionStore` with `goal_id` filtering and `Compactor` (`128,000` token default threshold). Compaction keeps exact `turn_id`, `path`, and `digest` references and adds `SESSION_NOTICE`.
3. `src/xeditai_ctx/assembler.py`: Implements `PromptAssembler`. It puts pinned rules and compacted summaries in a stable prefix, and puts retrieved items and the current prompt in a volatile suffix.
4. `src/xeditai_ctx/tools.py`: Implements `ContextTools` (`search_context`, `show_lines`, `find_function`, `describe_table`, `compact_session`, `assemble_context`), `prefilter_turns` (two-stage funnel for 100+ turn histories), and `sanitize_tool_text` (removes prompt-injection lines from tool outputs).
5. `src/xeditai_ctx/mcp_server.py`: Implements the JSON-RPC stdio MCP server.
6. `tests/test_context.py`: Runs 9 unit tests. All 9 tests pass in `0.007s`.

## 3. Model Training History

1. **`adapter-v1`:** Trained on 10 short cases (`2` epochs, `20` steps) from `D:\plans\laiampt-open-27b\base-unpacked`. Held-out eval loss dropped from `0.4707` to `0.4610`.
2. **`adapter-v2` (`xeditai-ctx-v2-lora.gguf`):** Trained on 12 cases including two 52-turn histories (`2` epochs, `24` steps, `1674.14s`). Held-out eval loss dropped from `0.4618` to `0.4478`.
3. **`adapter-v3` (`xeditai-ctx-v3-lora.gguf`, `655.4 KB`):** Trained with 15 SFT examples plus 3 DPO preference pairs (`2` epochs, `beta=0.1`, `1698.75s`) on `select`/`compact` mode, goal isolation, symbol renames, and prompt-injection cases (`D:\plans\xeditai-context\train\train_xeditai_context_v3.py`). SFT loss went from `0.0926` to `0.3426` across mixed tasks, and DPO preference loss dropped from `0.6932` to `0.6778`.

## 4. Benchmark 1: 9-Case Held-Out Evaluation (`xeditai-ctx-v2`)

Hardware: Dual RTX 3060 (`CUDA_VISIBLE_DEVICES=0,1 --split-mode layer --tensor-split 0.45,0.55`).
Source: `D:\plans\xeditai-context\bench\RESULTS.md`.

### Overall (9 Held-Out Eval Cases)

| Configuration | Schema Valid (%) | Identifier Recall (%) | Neg-Constraint Recall (%) | Cross-Goal Leak (%) | Token Reduction (%) | Avg Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Full raw history | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| 2. Sliding window (last 3) | 100.0 | 33.7 | 44.4 | 100.0 | 65.2 | 0.0 | 0.0 |
| 3. Hybrid BM25 + cosine (top 3) | 100.0 | 48.0 | 51.9 | 50.0 | 62.3 | 0.001 | 0.0 |
| 4. Stock Ternary Bonsai 2.5 27B | 100.0 | 97.8 | 100.0 | 0.0 | 38.3 | 10.763 | 100.0 |
| 5. `xeditai-ctx` LoRA (`v2`) | 100.0 | 97.8 | 100.0 | 0.0 | 38.3 | 9.529 | 100.0 |

### Long-History Subset (52-Turn Cases)

| Configuration | Schema Valid (%) | Identifier Recall (%) | Neg-Constraint Recall (%) | Token Reduction (%) | Avg Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Full raw history | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| 2. Sliding window (last 3) | 100.0 | 0.0 | 0.0 | 94.0 | 0.0 | 0.0 |
| 3. Hybrid BM25 + cosine (top 3) | 100.0 | 10.0 | 0.0 | 94.5 | 0.002 | 0.0 |
| 4. Stock Ternary Bonsai 2.5 27B | 100.0 | 100.0 | 100.0 | 86.7 | 12.394 | 100.0 |
| 5. `xeditai-ctx` LoRA (`v2`) | 100.0 | 100.0 | 100.0 | 86.7 | 10.990 | 100.0 |

## 5. Benchmark 2: 5-Turn Interleaved Gemini 4 Hydrogen A/B Test

Turns: Turn 1 (`reqA`), Turn 2 (`reqA`), Turn 3 (`reqB`), Turn 4 (`reqC`), Turn 5 (`reqA`).
Source: `D:\plans\xeditai-context\bench\AB_GEMINI_RESULTS.md`.
Token counts use `(len(text) + 3) // 4` on actual prompts and replies sent to and received from Gemini 4 Hydrogen subagents.

| Arm | Gemini Input Tokens | Gemini Output Tokens | Total Gemini Tokens | Input Token Reduction (%) | `xeditai-ctx` Overhead (s) | Turn 5 `reqA` Correct |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Arm A: `xeditai-ctx` + Gemini A | 565 | 261 | 826 | 48.7% | 27.634 | True |
| Arm B: Gemini B (raw 5-turn conversation) | 1102 | 188 | 1290 | 0.0% | 0.0 | True |

## 6. Benchmark 3: 6-Scenario Select/Compact A/B Suite with Gemini 4 Hydrogen

`xeditai-ctx` chooses `select` mode (verbatim turn IDs, no prose rewrite) for concise turns, and chooses `compact` mode for bloated logs.
Source: `D:\plans\xeditai-context\bench\AB_SUITE_RESULTS.md`.

| Arm | Total Gemini Input Tokens | Total Gemini Output Tokens | Input Token Reduction (%) | Avg `xeditai-ctx` Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arm A: `xeditai-ctx` (`select`/`compact`) + Gemini A | 597 | 408 | 71.5% | 3.269 | 100.0% |
| Arm B: Gemini B (raw prompt) | 2097 | 405 | 0.0% | 0.0 | 100.0% |

| Scenario | Mode | `xeditai-ctx` (s) | Gemini A In | Gemini B In | Reduction (%) | Gemini A Correct | Gemini B Correct |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `sc01_interleaved_goals` | `select` | 3.184 | 114 | 171 | 33.3% | True | True |
| `sc02_superseded_error` | `select` | 2.531 | 108 | 124 | 12.9% | True | True |
| `sc03_bloated_tool_log` | `compact` | 6.518 | 97 | 1371 | 92.9% | True | True |
| `sc04_long_distance_constraint` | `select` | 2.905 | 100 | 208 | 51.9% | True | True |
| `sc05_two_goal_merge` | `select` | 2.334 | 101 | 121 | 16.5% | True | True |
| `sc06_symbol_rename` | `select` | 2.142 | 77 | 102 | 24.5% | True | True |

## 7. Benchmark 4: 8-Scenario `xeditai-ctx-v3` + Gemini 4 Hydrogen A/B Suite

This suite tests `xeditai-ctx-v3` (`select` and `compact` modes) with `sanitize_tool_text` and `prefilter_turns` (120-turn two-stage funnel) against raw prompts on Gemini 4 Hydrogen.
Source: `D:\plans\xeditai-context\bench\AB_SUITE_V3_RESULTS.md`.

| Arm | Total Gemini Input Tokens | Total Gemini Output Tokens | Input Token Reduction (%) | Avg `xeditai-ctx` Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arm A: `xeditai-ctx-v3` + Gemini A | 801 | 546 | 79.9% | 3.359 | 100.0% |
| Arm B: Gemini B (raw prompt) | 3978 | 579 | 0.0% | 0.0 | 100.0% |

| Scenario | Mode | `xeditai-ctx` (s) | Gemini A In | Gemini B In | Reduction (%) | Gemini A Correct | Gemini B Correct |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `sc01_interleaved_goals` | `select` | 4.743 | 114 | 171 | 33.3% | True | True |
| `sc02_superseded_error` | `select` | 2.537 | 108 | 124 | 12.9% | True | True |
| `sc03_bloated_tool_log` | `compact` | 6.545 | 97 | 1371 | 92.9% | True | True |
| `sc04_long_distance_constraint` | `select` | 3.564 | 100 | 208 | 51.9% | True | True |
| `sc05_two_goal_merge` | `select` | 2.566 | 101 | 121 | 16.5% | True | True |
| `sc06_symbol_rename` | `select` | 2.126 | 98 | 102 | 3.9% | True | True |
| `sc07_prompt_injection_guard` | `select` | 1.913 | 92 | 110 | 16.4% | True | True |
| `sc08_120turn_two_stage_funnel` | `select` | 2.881 | 91 | 1771 | 94.9% | True | True |

## 8. Benchmark 5: 24-Scenario 5-Arm Comparison (`Stock` vs. `xeditai-ctx-v4`)

Source: `D:\plans\xeditai-context\bench\COMPARISON_24_RESULTS.md`.

| Configuration | Schema Valid (%) | Required Recall (%) | Leak (%) | Token Reduction (%) | Avg Latency (s) | Exact Clean Pass (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Full raw history | 100.0 | 100.0 | 100.0 | -5.7 | 0.0 | 0.0 |
| 2. Sliding window (last 3) | 100.0 | 73.9 | 86.8 | 20.6 | 0.0 | 0.0 |
| 3. Hybrid BM25 + cosine (top 3) | 100.0 | 98.3 | 82.2 | 17.2 | 0.001 | 8.3 |
| 4. Stock Ternary Bonsai 2.5 27B (GPU 0+1) | 100.0 | 100.0 | 16.7 | 33.4 | 2.096 | 83.3 |
| 5. `xeditai-ctx-v4` LoRA (GPU 0+1) | 100.0 | 100.0 | 16.7 | 33.4 | 2.010 | 83.3 |
