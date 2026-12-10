# A/B Downstream Test: Gemini 4 Hydrogen (With vs. Without xeditai-ctx)

5 interleaved turns (`1,2 -> reqA`, `3 -> reqB`, `4 -> reqC`, `5 -> reqA`).
Note: Token counts are measured on actual prompt and reply text sent to/from Gemini 4 Hydrogen subagents (`(len(text)+3)//4`). Hidden subagent system-prompt/tool-schema billing overhead is not exposed by `invoke_subagent`.

## Summary

| Arm | Gemini Input Tokens | Gemini Output Tokens | Total Gemini Tokens | Input Token Reduction (%) | xeditai-ctx Overhead (s) | Turn 5 reqA Correct |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Arm A: `xeditai-ctx` + Gemini A** | 565 | 261 | 826 | **48.7%** | 27.634 | True |
| **Arm B: Gemini B (raw 5-turn conversation)** | 1102 | 188 | 1290 | 0.0% | 0.0 | True |

## Per-Turn Breakdown

| Turn | Goal | xeditai-ctx (s) | Gemini A In | Gemini A Out | Gemini B In (cumulative) | Gemini B Out |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | reqA | 0.0 | 68 | 39 | 68 | 31 |
| 2 | reqA | 6.492 | 114 | 79 | 140 | 35 |
| 3 | reqB | 5.808 | 110 | 21 | 228 | 20 |
| 4 | reqC | 7.206 | 101 | 38 | 297 | 20 |
| 5 | reqA | 8.128 | 172 | 84 | 369 | 82 |
