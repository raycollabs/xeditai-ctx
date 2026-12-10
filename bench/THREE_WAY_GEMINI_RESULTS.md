# Isolated 3-Way Gemini 4 Hydrogen Comparison (6 Realistic Scenarios, Separate Servers)

Each curator ran in its own `llama-server.exe` process (killed and restarted between Stock and `v4`).
All downstream answers were verified with isolated Gemini 4 Hydrogen subagents.

## Aggregate

| Arm | Gemini Input Tokens | Input Token Reduction (%) | Avg Curator Latency (s) | Downstream Gemini Correct (%) |
| --- | ---: | ---: | ---: | ---: |
| **Arm A: Gemini behind `xeditai-ctx-v4` LoRA** | 567 | **90.9%** | **2.603** | **100.0%** |
| **Arm B: Gemini behind Stock Ternary Bonsai 2.5** | 566 | 90.9% | 2.937 | 100.0% |
| **Arm C: Gemini Raw (no curator)** | 6212 | 0.0% | 0.0 | 100.0% |

## Per-Scenario Breakdown

| Scenario | Raw In | Stock In (Red %) | `v4` In (Red %) | Stock Lat (s) | `v4` Lat (s) | Gemini Correct (All 3 Arms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| sc01_interleaved_goals | 171 | 114 (33.3%) | 114 (33.3%) | 2.098 | 1.812 | True |
| sc03_bloated_tool_log | 1371 | 97 (92.9%) | 98 (92.9%) | 5.996 | 5.709 | True |
| sc04_long_distance_constraint | 208 | 100 (51.9%) | 100 (51.9%) | 2.239 | 1.957 | True |
| sc08_120turn_two_stage_funnel | 1771 | 91 (94.9%) | 91 (94.9%) | 2.53 | 2.22 | True |
| sc23_120turn_snapshot | 1376 | 83 (94.0%) | 83 (94.0%) | 2.305 | 1.977 | True |
| sc24_120turn_redact | 1315 | 81 (93.8%) | 81 (93.8%) | 2.451 | 1.94 | True |
