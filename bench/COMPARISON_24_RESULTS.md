# 24-Scenario 5-Arm Comparison (Stock Bonsai 2.5 vs. `xeditai-ctx-v4`)

| Configuration | Schema Valid (%) | Required Recall (%) | Leak (%) | Token Reduction (%) | Avg Latency (s) | Exact Clean Pass (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Full raw history | 100.0 | 100.0 | 100.0 | -5.7 | 0.0 | 0.0 |
| 2. Sliding window (last 3) | 100.0 | 73.9 | 86.8 | 20.6 | 0.0 | 0.0 |
| 3. Hybrid BM25 + cosine (top 3) | 100.0 | 98.3 | 82.2 | 17.2 | 0.001 | 8.3 |
| 4. Stock Ternary Bonsai 2.5 27B (GPU 0+1) | 100.0 | 100.0 | 16.7 | 33.4 | 2.096 | 83.3 |
| 5. xeditai-ctx-v4 LoRA (GPU 0+1) | 100.0 | 100.0 | 16.7 | 33.4 | 2.01 | 83.3 |
