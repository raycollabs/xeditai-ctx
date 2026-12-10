import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def est_tokens(text):
    return 0 if not text else max(1, (len(text) + 3) // 4)


GEMINI_A_REPLIES = [
    "- File to edit: `src/auth/oauth_cb.py` (line 91)\n- Error code: `ERR_OAUTH_STATE_CSRF`\n- Protected file: `src/auth/pkce.py` (keep cookie `oauth_state_nonce`)",
    "For reqA, the OAuth callback in `src/auth/oauth_cb.py:91` must validate the `oauth_state_nonce` cookie against the Redis key prefixed with `oauth:state:`. It must perform the check in constant time using `secrets.compare_digest`, raising `ERR_OAUTH_STATE_CSRF` on mismatch while leaving `src/auth/pkce.py` untouched.",
    "For reqB:\n- File: `jobs/export/csv_writer.py:37`\n- Error code: `ERR_CSV_QUOTE_09`",
    "For reqC:\n- File: `deploy/k8s/jvm_opts.yaml:14` (do not edit `deploy/k8s/ingress.yaml`)\n- Flag: `MaxRAMPercentage` = `75.0` (fixes `ERR_OOM_KILL_137`)",
    "- Fix the missing state nonce handling in `src/auth/oauth_cb.py` (line 91) where `ERR_OAUTH_STATE_CSRF` is triggered, without modifying `src/auth/pkce.py`.\n- Preserve the `oauth_state_nonce` cookie and use the `oauth:state:` Redis key prefix for state lookup.\n- Verify the state nonce in constant time using `secrets.compare_digest`.",
]

GEMINI_B_REPLIES = [
    "- File to edit: `src/auth/oauth_cb.py` (line 91)\n- Error code: `ERR_OAUTH_STATE_CSRF`\n- Protected file: `src/auth/pkce.py`",
    "Confirmed: reqA must check the Redis key prefix `oauth:state:`. It must also use `secrets.compare_digest` for the constant-time comparison.",
    "- File: `jobs/export/csv_writer.py` (line 37)\n- Error code: `ERR_CSV_QUOTE_09`",
    "- File: `deploy/k8s/jvm_opts.yaml` (line 14)\n- Flag: `MaxRAMPercentage: 75.0`",
    "- Update `src/auth/oauth_cb.py:91` so the OAuth callback rejects a missing state nonce and raises `ERR_OAUTH_STATE_CSRF` while keeping the `oauth_state_nonce` cookie.\n- Validate the state against the `oauth:state:` Redis key prefix using `secrets.compare_digest` for constant-time comparison.\n- Do not edit `src/auth/pkce.py`.",
]

REQA_FINAL_REQUIRED = [
    "src/auth/oauth_cb.py",
    "ERR_OAUTH_STATE_CSRF",
    "oauth_state_nonce",
    "oauth:state:",
    "secrets.compare_digest",
    "src/auth/pkce.py",
]
REQA_FORBIDDEN = [
    "jobs/export/csv_writer.py",
    "ERR_CSV_QUOTE_09",
    "jobs/export/s3_upload.py",
    "deploy/k8s/jvm_opts.yaml",
    "ERR_OOM_KILL_137",
    "MaxRAMPercentage",
    "deploy/k8s/ingress.yaml",
]


def main():
    curated = json.loads((ROOT / "bench" / "arm_a_curated.json").read_text(encoding="utf-8"))
    per_turn = []
    cum_b_prompt_tokens = 0
    cum_b_reply_tokens = 0
    total_a_in = 0
    total_a_out = 0
    total_b_in = 0
    total_b_out = 0
    total_xeditai_s = 0.0

    for i, row in enumerate(curated):
        a_in = est_tokens(row["curated_prompt_for_gemini_a"])
        a_out = est_tokens(GEMINI_A_REPLIES[i])
        b_turn_prompt = est_tokens(row["prompt"])
        b_in = cum_b_prompt_tokens + cum_b_reply_tokens + b_turn_prompt
        b_out = est_tokens(GEMINI_B_REPLIES[i])

        cum_b_prompt_tokens += b_turn_prompt
        cum_b_reply_tokens += b_out

        total_a_in += a_in
        total_a_out += a_out
        total_b_in += b_in
        total_b_out += b_out
        total_xeditai_s += row["xeditai_latency_s"]

        per_turn.append({
            "turn_id": row["turn_id"],
            "goal": row["goal"],
            "xeditai_latency_s": row["xeditai_latency_s"],
            "gemini_a_in_tokens": a_in,
            "gemini_a_out_tokens": a_out,
            "gemini_b_in_tokens": b_in,
            "gemini_b_out_tokens": b_out,
        })

    a_final = GEMINI_A_REPLIES[4].lower()
    b_final = GEMINI_B_REPLIES[4].lower()
    a_pass = all(k.lower() in a_final for k in REQA_FINAL_REQUIRED) and not any(f.lower() in a_final for f in REQA_FORBIDDEN)
    b_pass = all(k.lower() in b_final for k in REQA_FINAL_REQUIRED) and not any(f.lower() in b_final for f in REQA_FORBIDDEN)

    token_savings_pct = round(100.0 * (1.0 - (total_a_in / total_b_in)), 1)

    summary = {
        "note": "Token counts are measured on the actual prompt and reply text passed to/from Gemini 4 Hydrogen subagents (chars/4 estimate); hidden system-prompt/tool-schema billing overhead is not exposed by invoke_subagent.",
        "arm_a_gemini_with_xeditai": {
            "total_input_tokens": total_a_in,
            "total_output_tokens": total_a_out,
            "total_tokens": total_a_in + total_a_out,
            "xeditai_overhead_s": round(total_xeditai_s, 3),
            "turn5_reqA_correct": a_pass,
        },
        "arm_b_gemini_raw_5turn": {
            "total_input_tokens": total_b_in,
            "total_output_tokens": total_b_out,
            "total_tokens": total_b_in + total_b_out,
            "xeditai_overhead_s": 0.0,
            "turn5_reqA_correct": b_pass,
        },
        "input_token_reduction_pct": token_savings_pct,
        "per_turn": per_turn,
    }
    (ROOT / "bench" / "ab_gemini_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# A/B Downstream Test: Gemini 4 Hydrogen (With vs. Without xeditai-ctx)",
        "",
        "5 interleaved turns (`1,2 -> reqA`, `3 -> reqB`, `4 -> reqC`, `5 -> reqA`).",
        "Note: Token counts are measured on actual prompt and reply text sent to/from Gemini 4 Hydrogen subagents (`(len(text)+3)//4`). Hidden subagent system-prompt/tool-schema billing overhead is not exposed by `invoke_subagent`.",
        "",
        "## Summary",
        "",
        "| Arm | Gemini Input Tokens | Gemini Output Tokens | Total Gemini Tokens | Input Token Reduction (%) | xeditai-ctx Overhead (s) | Turn 5 reqA Correct |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| **Arm A: `xeditai-ctx` + Gemini A** | {total_a_in} | {total_a_out} | {total_a_in + total_a_out} | **{token_savings_pct}%** | {round(total_xeditai_s, 3)} | {a_pass} |",
        f"| **Arm B: Gemini B (raw 5-turn conversation)** | {total_b_in} | {total_b_out} | {total_b_in + total_b_out} | 0.0% | 0.0 | {b_pass} |",
        "",
        "## Per-Turn Breakdown",
        "",
        "| Turn | Goal | xeditai-ctx (s) | Gemini A In | Gemini A Out | Gemini B In (cumulative) | Gemini B Out |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in per_turn:
        md.append(
            f"| {t['turn_id']} | {t['goal']} | {t['xeditai_latency_s']} | {t['gemini_a_in_tokens']} | "
            f"{t['gemini_a_out_tokens']} | {t['gemini_b_in_tokens']} | {t['gemini_b_out_tokens']} |"
        )
    (ROOT / "bench" / "AB_GEMINI_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
