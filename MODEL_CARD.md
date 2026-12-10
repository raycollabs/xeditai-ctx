# Model Card: `xeditai-ctx` (`v4`)

## 1. Overview

`xeditai-ctx` is a LoRA adapter on **Ternary Bonsai 2.5 27B**.
It curates multi-turn coding conversations before a large downstream LLM runs.
It chooses `select` mode (returns verbatim turn IDs with zero rewrite) for short turns, and chooses `compact` mode for bloated logs.

## 2. Training Details

- **Base model:** Ternary Bonsai 2.5 27B (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`).
- **Adapter config:** LoRA rank `r=16`, `lora_alpha=32`, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj` on the last 4 transformer layers.
- **Training data:** `57` SFT examples and `8` DPO preference pairs (`beta=0.1`, `1` epoch, `1782.04s`).
- **Exported artifact:** `xeditai-ctx-v4-lora.gguf` (`1.31 MB`, `f16`).
- **License:** Apache License 2.0.

## 3. Verified Evaluation Summary

Evaluated on 6 realistic multi-turn scenarios (`12–120` turns) with isolated **Gemini 4 Hydrogen** subagents and separate `llama-server.exe` processes:

| Arm | Gemini Input Tokens | Input Token Reduction (%) | Avg Curator Latency (s) | Downstream Gemini Correct (%) |
| --- | ---: | ---: | ---: | ---: |
| Gemini behind `xeditai-ctx-v4` LoRA | 567 | 90.9% | 2.603 | 100.0% |
| Gemini behind Stock Ternary Bonsai 2.5 | 566 | 90.9% | 2.937 | 100.0% |
| Gemini Raw (no curator) | 6212 | 0.0% | 0.0 | 100.0% |

Note: Stock Ternary Bonsai 2.5 paired with `xeditai-ctx` achieves the same `90.9%` token reduction on these 6 scenarios. The measured advantage of `xeditai-ctx-v4` is `11.4%` lower curator latency (`2.603s` vs `2.937s`).

## 4. Disclaimer

All tests and benchmarks were run as documented, and the reported results are genuine for those test conditions.
This model and its outputs are provided "as is" under Apache License 2.0, without warranty or guarantee.
Users must verify outputs for their own workload and assume full responsibility for any use.
