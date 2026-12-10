import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from run_benchmark import BASE_URL, call_curator, estimate_tokens, serialize_turns, start_server

PROMPTS_5TURN = [
    {
        "turn_id": 1,
        "goal": "reqA",
        "text": (
            "[reqA] In src/auth/oauth_cb.py:91, OAuth callback accepts a missing state nonce and raises "
            "ERR_OAUTH_STATE_CSRF. Inspect the rule: keep cookie oauth_state_nonce and do not edit src/auth/pkce.py. "
            "Respond with the exact file to edit, the error code, and the protected file."
        ),
    },
    {
        "turn_id": 2,
        "goal": "reqA",
        "text": (
            "[reqA] Also check redis key prefix oauth:state: and use secrets.compare_digest for constant-time check. "
            "Confirm the two invariants for reqA in 2 short sentences."
        ),
    },
    {
        "turn_id": 3,
        "goal": "reqB",
        "text": (
            "[reqB] Separate billing job: in jobs/export/csv_writer.py:37, fix ERR_CSV_QUOTE_09 whereRFC4180 quotes "
            "break on embedded commas. Do not edit jobs/export/s3_upload.py. Reply with the file and error code for reqB."
        ),
    },
    {
        "turn_id": 4,
        "goal": "reqC",
        "text": (
            "[reqC] Separate infra task: in deploy/k8s/jvm_opts.yaml:14, fix ERR_OOM_KILL_137 by setting "
            "MaxRAMPercentage to 75.0. Do not edit deploy/k8s/ingress.yaml. Reply with the file and flag for reqC."
        ),
    },
    {
        "turn_id": 5,
        "goal": "reqA",
        "text": (
            "Now back to reqA: write the final implementation checklist (3 bullet points) for fixing the OAuth "
            "callback bug, listing only reqA files, symbols, and constraints. Do not include anything from reqB or reqC."
        ),
    },
]


def main():
    # Sample: Run xeditai-ctx LoRA on 5 interleaved turns and save curated prompts for Gemini A.
    adapter = ROOT / "xeditai-ctx-v2-lora.gguf"
    server, log_file = start_server(adapter)
    results = []
    try:
        from urllib.request import Request, urlopen
        req = Request(BASE_URL + "/lora-adapters", b'[{"id":0,"scale":1.0}]', {"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as resp:
            json.load(resp)

        history = []
        for item in PROMPTS_5TURN:
            if history:
                case = {"query": item["text"], "turns": list(history)}
                curated_text, lat, valid, parsed = call_curator(case)
            else:
                curated_text, lat, valid, parsed = "", 0.0, True, None

            raw_hist_text = serialize_turns(history)
            raw_tokens = estimate_tokens(raw_hist_text) + estimate_tokens(item["text"])
            curated_prompt = (
                f"Curated context:\n{curated_text}\n\nCurrent prompt:\n{item['text']}"
                if curated_text
                else item["text"]
            )
            curated_tokens = estimate_tokens(curated_prompt)
            results.append({
                "turn_id": item["turn_id"],
                "goal": item["goal"],
                "prompt": item["text"],
                "curated_context": curated_text,
                "curated_prompt_for_gemini_a": curated_prompt,
                "xeditai_latency_s": round(lat, 3),
                "xeditai_schema_valid": valid,
                "raw_turn_input_tokens_est": raw_tokens,
                "curated_turn_input_tokens_est": curated_tokens,
            })
            history.append({"turn_id": item["turn_id"], "role": "user", "text": item["text"]})
    finally:
        server.terminate()
        server.wait(timeout=30)
        log_file.close()

    out = ROOT / "bench" / "arm_a_curated.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(results)} turns)")


if __name__ == "__main__":
    main()
