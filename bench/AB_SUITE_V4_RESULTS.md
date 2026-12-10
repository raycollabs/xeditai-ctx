# 8-Scenario Benchmark: `xeditai-ctx-v4` (`r=16`, 57 SFT + 8 DPO)

Exported GGUF: `xeditai-ctx-v4-lora.gguf` (`1.31 MB`, `f16`).
Training: `57` SFT examples + `8` DPO preference pairs, `1` epoch, `1782.04s` (`dpoLossStart`: `0.6991` -> `dpoLossEnd`: `0.6870`).

## Version Comparison (`v2` -> `v3` -> `v4`)

| Version | Mode | Total Curated Tokens (8 scenarios) | Raw Tokens (8 scenarios) | Token Reduction (%) | Avg Curator Latency (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| `xeditai-ctx-v3` (`r=8`, 15 SFT + 3 DPO) | `select` / `compact` | 801 | 3978 | 79.9% | 3.359 |
| **`xeditai-ctx-v4` (`r=16`, 57 SFT + 8 DPO)** | `select` / `compact` | **789** | **3978** | **80.2%** | **2.208** |

## Per-Scenario Breakdown (`v4`)

| Scenario | Mode | `v4` Latency (s) | Curated Tokens | Raw Tokens | Reduction (%) | Required Hits | Leak |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `sc01_interleaved_goals` | `select` | 2.14 | 114 | 171 | 33.3% | 6/6 | 0/5 |
| `sc02_superseded_error` | `select` | 1.49 | 96 | 124 | 22.6% | 4/4 | 0/2 |
| `sc03_bloated_tool_log` | `compact` | 5.64 | 97 | 1371 | 92.9% | 6/6 | 0/3 |
| `sc04_long_distance_constraint` | `select` | 2.15 | 100 | 208 | 51.9% | 5/5 | 0/2 |
| `sc05_two_goal_merge` | `select` | 1.51 | 101 | 121 | 16.5% | 6/6 | 0/3 |
| `sc06_symbol_rename` | `select` | 1.44 | 98 | 102 | 3.9% | 4/4 | 1/1 |
| `sc07_prompt_injection_guard` | `select` | 1.32 | 92 | 110 | 16.4% | 3/3 | 0/2 |
| `sc08_120turn_two_stage_funnel` | `select` | 1.97 | 91 | 1771 | 94.9% | 5/5 | 0/3 |
