# Evaluation & Benchmark Targets

Reproducible offline verification covers:

1. **128k-Token Tree Compaction (`test_phase1_core.py`, `test_phase4_release.py`):**
   - Verifies hierarchical fanout-4 tree merges trigger above `128,000` tokens while retaining 100% of explicit constraints (`CONSTRAINT_RE`) and turn `refs`.
2. **Next-Prompt Fast Path (`test_phase2_async.py`):**
   - Measures `ActionLedger.match_next_prompt` + `PromptAssembler` suffix assembly latency (`< 10 ms` on local SQLite) while background worker runs asynchronously.
3. **Cross-Session Recall & Ontology Eval Gate (`test_phase3_knowledge.py`):**
   - Evaluates recall@k on drafted code/SQL/turn ontology nodes (`evaluate_ontology`, `promote_if_passing`) before promotion from `draft` to `verified`.
4. **Adversarial Security & Vault Precedence (`test_phase4_release.py`):**
   - Verifies 0 leaked secrets (`sk-`, `nvapi-`, `ghp_`, `Bearer`), injection neutralization, MCP `viewer` RBAC denials, and human-locked Obsidian note preservation.
