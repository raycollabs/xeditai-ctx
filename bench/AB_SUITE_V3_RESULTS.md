# 8-Scenario A/B Suite: `xeditai-ctx-v3` (SFT + DPO) + Gemini 4 Hydrogen

## Aggregate

| Arm | Total Gemini Input Tokens | Total Gemini Output Tokens | Input Token Reduction (%) | Avg `xeditai-ctx` Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Arm A: `xeditai-ctx-v3` + Gemini A** | 801 | 546 | **79.9%** | 3.359 | 100.0% |
| **Arm B: Gemini B (raw prompt)** | 3978 | 579 | 0.0% | 0.0 | 100.0% |

## Per-Scenario Breakdown

| Scenario | Mode | `xeditai-ctx` (s) | Gemini A In | Gemini B In | Reduction (%) | Gemini A Correct | Gemini B Correct |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| sc01_interleaved_goals | select | 4.743 | 114 | 171 | 33.3% | True | True |
| sc02_superseded_error | select | 2.537 | 108 | 124 | 12.9% | True | True |
| sc03_bloated_tool_log | compact | 6.545 | 97 | 1371 | 92.9% | True | True |
| sc04_long_distance_constraint | select | 3.564 | 100 | 208 | 51.9% | True | True |
| sc05_two_goal_merge | select | 2.566 | 101 | 121 | 16.5% | True | True |
| sc06_symbol_rename | select | 2.126 | 98 | 102 | 3.9% | True | True |
| sc07_prompt_injection_guard | select | 1.913 | 92 | 110 | 16.4% | True | True |
| sc08_120turn_two_stage_funnel | select | 2.881 | 91 | 1771 | 94.9% | True | True |
