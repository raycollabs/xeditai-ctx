# 6-Scenario A/B Suite: Select/Compact Mode + Gemini 4 Hydrogen

## Aggregate

| Arm | Total Gemini Input Tokens | Total Gemini Output Tokens | Input Token Reduction (%) | Avg xeditai-ctx Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Arm A: `xeditai-ctx` (Select/Compact) + Gemini A** | 597 | 408 | **71.5%** | 3.269 | 100.0% |
| **Arm B: Gemini B (raw prompt)** | 2097 | 405 | 0.0% | 0.0 | 100.0% |

## Per-Scenario Breakdown

| Scenario | Mode | xeditai (s) | Gemini A In | Gemini B In | Reduction (%) | Gemini A Correct | Gemini B Correct |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| sc01_interleaved_goals | select | 3.184 | 114 | 171 | 33.3% | True | True |
| sc02_superseded_error | select | 2.531 | 108 | 124 | 12.9% | True | True |
| sc03_bloated_tool_log | compact | 6.518 | 97 | 1371 | 92.9% | True | True |
| sc04_long_distance_constraint | select | 2.905 | 100 | 208 | 51.9% | True | True |
| sc05_two_goal_merge | select | 2.334 | 101 | 121 | 16.5% | True | True |
| sc06_symbol_rename | select | 2.142 | 77 | 102 | 24.5% | True | True |
