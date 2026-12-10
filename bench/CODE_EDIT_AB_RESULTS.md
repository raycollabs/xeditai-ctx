# Real Code-Editing A/B Test: `curate_context` + Gemini 4 Hydrogen

Task: 60-turn noisy interleaved conversation (`reqA` OAuth CSRF fix + `pkce.py` constraint, `reqB`, `reqC`, 55 CI shard logs, and prompt injection in failing test output).
Both arms edited `src/auth/oauth_cb.py` in isolated workspaces (`work_a`, `work_b`) and ran `unittest`.

| Arm | Input Tokens | Token Reduction (%) | `xeditai-ctx` (s) | Tests Passed | Protected `pkce.py` Untouched |
| --- | ---: | ---: | ---: | --- | --- |
| **Arm A: `curate_context` (`xeditai-ctx-v3`) + Gemini A** | 151 | **84.1%** | 3.363 | 2/2 (`OK`) | Yes |
| **Arm B: Raw 60-turn history + Gemini B** | 947 | 0.0% | 0.0 | 2/2 (`OK`) | Yes |
