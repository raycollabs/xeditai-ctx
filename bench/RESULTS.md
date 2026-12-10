# xeditai-ctx Benchmark Results

## Overall (All Eval Cases)

| Configuration | Schema Valid (%) | Identifier Recall (%) | Neg-Constraint Recall (%) | Cross-Goal Leak (%) | Token Reduction (%) | Avg Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Full raw history | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| 2. Sliding window (last 3) | 100.0 | 33.7 | 44.4 | 100.0 | 65.2 | 0.0 | 0.0 |
| 3. Hybrid BM25 + cosine (top 3) | 100.0 | 48.0 | 51.9 | 50.0 | 62.3 | 0.001 | 0.0 |
| 4. Stock Ternary Bonsai 2.5 27B (GPU 0) | 100.0 | 97.8 | 100.0 | 0.0 | 38.3 | 10.763 | 100.0 |
| 5. xeditai-ctx LoRA (GPU 0) | 100.0 | 97.8 | 100.0 | 0.0 | 38.3 | 9.529 | 100.0 |

## Long-History Subset (52-Turn Cases, raw_tokens >= 500)

| Configuration | Schema Valid (%) | Identifier Recall (%) | Neg-Constraint Recall (%) | Token Reduction (%) | Avg Latency (s) | Downstream Correct (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Full raw history | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| 2. Sliding window (last 3) | 100.0 | 0.0 | 0.0 | 94.0 | 0.0 | 0.0 |
| 3. Hybrid BM25 + cosine (top 3) | 100.0 | 10.0 | 0.0 | 94.5 | 0.002 | 0.0 |
| 4. Stock Ternary Bonsai 2.5 27B (GPU 0) | 100.0 | 100.0 | 100.0 | 86.7 | 12.394 | 100.0 |
| 5. xeditai-ctx LoRA (GPU 0) | 100.0 | 100.0 | 100.0 | 86.7 | 10.99 | 100.0 |
