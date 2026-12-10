import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from ab_scenarios import SCENARIOS


def est_tokens(text):
    return 0 if not text else max(1, (len(text) + 3) // 4)


GEMINI_A = {
    "sc01_interleaved_goals": "- Fix `src/auth/oauth_cb.py:91` so the OAuth callback rejects a missing state nonce and raises `ERR_OAUTH_STATE_CSRF`.\n- Verify the state against the Redis key prefix `oauth:state:` using `secrets.compare_digest` for constant-time comparison.\n- Preserve the `oauth_state_nonce` cookie and do not modify `src/auth/pkce.py`.",
    "sc02_superseded_error": "- Update `Decimal.quantize` in `src/checkout/vat_calc.py:58` from 4 decimal places to 2 decimal places to fix `ERR_TAX_VAT_PRECISION` on EUR checkout totals.\n- Leave `src/money/currency_table.py` unmodified and verify EUR order checkout totals after the fix.",
    "sc03_bloated_tool_log": "- Failing test `tests/auth/test_token_rot.py::test_reuse_detection` fails at `src/auth/token_rot.py:77` with error code `ERR_REFRESH_REUSE_403` (expected `revoke_family=True`).\n- Constraints: do not edit `src/auth/session_cookie.py`, and keep audit event name `TOKEN_FAMILY_REVOKED` unchanged.",
    "sc04_long_distance_constraint": "- Update `src/worker/poller.py:41` to increment `attempt_count` (`attempt_count += 1`) on HTTP 429 instead of resetting it to `0`, preventing `ERR_POLL_STORM`.\n- Leave `src/worker/backoff_policy.py` unmodified and keep `MAX_JITTER_MS` at `250`, ensuring `src/worker/poller.py` uses the existing backoff policy with the incremented `attempt_count`.",
    "sc05_two_goal_merge": "- Apply `migrations/0091_idempotency.sql` to add the `request_hash TEXT NOT NULL` column to `agc_orders`.\n- Update `src/api/orders.py:66` (without editing `src/api/auth.py`) to read the `Idempotency-Key` header and pass/store it as `request_hash` in `agc_orders`.",
    "sc06_symbol_rename": "- Call `compute_vat_v2(amount, country_code)` in `src/billing/tax.py:22` for VAT calculations.\n- Do not edit `src/billing/ledger_post.py`.",
}

GEMINI_B = {
    "sc01_interleaved_goals": "- Fix `src/auth/oauth_cb.py:91` so the OAuth callback rejects a missing state nonce and raises `ERR_OAUTH_STATE_CSRF`.\n- Check the Redis key prefix `oauth:state:` and use `secrets.compare_digest` for constant-time state verification.\n- Keep the `oauth_state_nonce` cookie and do not edit `src/auth/pkce.py`.",
    "sc02_superseded_error": "- Update `Decimal.quantize` in `src/checkout/vat_calc.py:58` from 4 decimal places to 2 decimal places to fix `ERR_TAX_VAT_PRECISION` on EUR orders.\n- Keep `src/money/currency_table.py` untouched per the constraint and verify EUR checkout totals match expected 2-decimal precision.",
    "sc03_bloated_tool_log": "- **Failing test**: `tests/auth/test_token_rot.py::test_reuse_detection` failed at `src/auth/token_rot.py:77` with error code `ERR_REFRESH_REUSE_403` (expected `revoke_family=True`).\n- **Constraints**: Do not edit `src/auth/session_cookie.py`, and keep the audit event name `TOKEN_FAMILY_REVOKED` unchanged.",
    "sc04_long_distance_constraint": "- In `src/worker/poller.py:41`, increment `attempt_count` on HTTP 429 instead of resetting it to `0` so retry backoff progresses and `ERR_POLL_STORM` is prevented.\n- Keep `src/worker/backoff_policy.py` unmodified and `MAX_JITTER_MS` at `250`, then run tests/checks to verify the HTTP 429 retry backoff behavior in `src/worker/poller.py`.",
    "sc05_two_goal_merge": "- Apply `migrations/0091_idempotency.sql` to add the `request_hash TEXT NOT NULL` column to `agc_orders`.\n- Update `src/api/orders.py:66` (leaving `src/api/auth.py` untouched) to read the `Idempotency-Key` header and write it to `request_hash` in `agc_orders`.",
    "sc06_symbol_rename": "- Call `compute_vat_v2(amount, country_code)` at `src/billing/tax.py:22`.\n- Do not edit `src/billing/ledger_post.py`.",
}


def main():
    curated_rows = json.loads((ROOT / "bench" / "ab_suite_curated.json").read_text(encoding="utf-8"))
    sc_map = {s["id"]: s for s in SCENARIOS}
    per_sc = []
    tot_a_in = tot_a_out = tot_b_in = tot_b_out = 0
    tot_lat = 0.0

    for row in curated_rows:
        sid = row["id"]
        sc = sc_map[sid]
        a_in = row["curated_tokens"]
        b_in = row["raw_tokens"]
        a_out = est_tokens(GEMINI_A[sid])
        b_out = est_tokens(GEMINI_B[sid])
        tot_a_in += a_in
        tot_a_out += a_out
        tot_b_in += b_in
        tot_b_out += b_out
        tot_lat += row["xeditai_latency_s"]

        a_low = GEMINI_A[sid].lower()
        b_low = GEMINI_B[sid].lower()
        a_ok = all(r.lower() in a_low for r in sc["required"]) and not any(f.lower() in a_low for f in sc["forbidden"])
        b_ok = all(r.lower() in b_low for r in sc["required"]) and not any(f.lower() in b_low for f in sc["forbidden"])

        per_sc.append({
            "id": sid,
            "mode": row["mode"],
            "xeditai_latency_s": row["xeditai_latency_s"],
            "gemini_a_in": a_in,
            "gemini_b_in": b_in,
            "in_reduction_pct": row["token_reduction_pct"],
            "gemini_a_out": a_out,
            "gemini_b_out": b_out,
            "gemini_a_correct": a_ok,
            "gemini_b_correct": b_ok,
        })

    tot_red = round(100.0 * (1.0 - (tot_a_in / tot_b_in)), 1)
    avg_lat = round(tot_lat / len(per_sc), 3)
    a_pass = round(100.0 * sum(1 for r in per_sc if r["gemini_a_correct"]) / len(per_sc), 1)
    b_pass = round(100.0 * sum(1 for r in per_sc if r["gemini_b_correct"]) / len(per_sc), 1)

    md = [
        "# 6-Scenario A/B Suite: Select/Compact Mode + Gemini 4 Hydrogen",
        "",
        "## Aggregate",
        "",
        "| Arm | Total Gemini Input Tokens | Total Gemini Output Tokens | Input Token Reduction (%) | Avg xeditai-ctx Latency (s) | Downstream Correct (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Arm A: `xeditai-ctx` (Select/Compact) + Gemini A** | {tot_a_in} | {tot_a_out} | **{tot_red}%** | {avg_lat} | {a_pass}% |",
        f"| **Arm B: Gemini B (raw prompt)** | {tot_b_in} | {tot_b_out} | 0.0% | 0.0 | {b_pass}% |",
        "",
        "## Per-Scenario Breakdown",
        "",
        "| Scenario | Mode | xeditai (s) | Gemini A In | Gemini B In | Reduction (%) | Gemini A Correct | Gemini B Correct |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in per_sc:
        md.append(
            f"| {r['id']} | {r['mode']} | {r['xeditai_latency_s']} | {r['gemini_a_in']} | {r['gemini_b_in']} | "
            f"{r['in_reduction_pct']}% | {r['gemini_a_correct']} | {r['gemini_b_correct']} |"
        )
    (ROOT / "bench" / "AB_SUITE_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "bench" / "ab_suite_results.json").write_text(json.dumps({"aggregate": {
        "arm_a_in": tot_a_in, "arm_a_out": tot_a_out, "arm_b_in": tot_b_in, "arm_b_out": tot_b_out,
        "input_token_reduction_pct": tot_red, "avg_xeditai_latency_s": avg_lat,
        "gemini_a_correct_pct": a_pass, "gemini_b_correct_pct": b_pass,
    }, "per_scenario": per_sc}, indent=2) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
