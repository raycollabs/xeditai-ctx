import argparse
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "xeditai-ctx" / "src"))

from ab_scenarios import SCENARIOS, SELECT_COMPACT_SCHEMA, SELECT_COMPACT_SYSTEM_PROMPT
from run_benchmark import BASE_URL, estimate_tokens, serialize_turns, start_server
from xeditai_ctx.tools import prefilter_turns, sanitize_tool_text


def call_select_compact(turns, final_prompt):
    # Sample: Call xeditai-ctx in Select/Compact mode. Return curated text, latency, mode, and valid flag.
    payload = {"query": final_prompt, "turns": turns}
    body = {
        "model": "xeditai-ctx",
        "messages": [
            {"role": "system", "content": SELECT_COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_tokens": 256,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "select_compact", "strict": True, "schema": SELECT_COMPACT_SCHEMA},
        },
    }
    t0 = time.monotonic()
    req = Request(BASE_URL + "/v1/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as resp:
        res = json.load(resp)
    elapsed = time.monotonic() - t0
    raw = res["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(raw)
        valid = (
            isinstance(parsed, dict)
            and parsed.get("mode") in ("select", "compact")
            and isinstance(parsed.get("selected_turn_ids"), list)
            and all(isinstance(x, int) for x in parsed["selected_turn_ids"])
            and isinstance(parsed.get("brief"), str)
        )
    except json.JSONDecodeError:
        parsed, valid = None, False

    if not valid:
        return raw, elapsed, "error", False, []

    selected = set(parsed["selected_turn_ids"])
    if parsed["mode"] == "select" and not parsed["brief"].strip():
        kept = [t for t in turns if t["turn_id"] in selected]
        curated = serialize_turns(kept)
    else:
        curated = parsed["brief"].strip()
    return curated, elapsed, parsed["mode"], True, parsed["selected_turn_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=ROOT / "xeditai-ctx-v3-lora.gguf")
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "ab_suite_curated_v3.json")
    args = parser.parse_args()
    adapter = args.adapter if args.adapter.exists() else None
    server, log_file = start_server(adapter)
    rows = []
    try:
        if adapter is not None:
            req = Request(BASE_URL + "/lora-adapters", b'[{"id":0,"scale":1.0}]', {"Content-Type": "application/json"})
            with urlopen(req, timeout=30) as resp:
                json.load(resp)

        for sc in SCENARIOS:
            raw_hist = serialize_turns(sc["turns"])
            raw_prompt = f"{raw_hist}\n\n{sc['final_prompt']}"
            raw_tokens = estimate_tokens(raw_prompt)

            sanitized = [
                {**t, "text": sanitize_tool_text(t["text"]) if t.get("role") == "tool" else t["text"]}
                for t in sc["turns"]
            ]
            candidates = prefilter_turns(sc["final_prompt"], sanitized, top_k=12, keep_recent=2)
            curated_ctx, lat, mode, valid, sel_ids = call_select_compact(candidates, sc["final_prompt"])
            curated_prompt = f"Curated context:\n{curated_ctx}\n\nCurrent prompt:\n{sc['final_prompt']}"
            curated_tokens = estimate_tokens(curated_prompt)
            reduction = round(100.0 * (1.0 - (curated_tokens / raw_tokens)), 1)

            lower = curated_ctx.lower()
            req_hits = sum(1 for r in sc["required"] if r.lower() in lower)
            forb_hits = sum(1 for f in sc["forbidden"] if f.lower() in lower)

            rows.append({
                "id": sc["id"],
                "title": sc["title"],
                "mode": mode,
                "valid": valid,
                "selected_turn_ids": sel_ids,
                "xeditai_latency_s": round(lat, 3),
                "raw_tokens": raw_tokens,
                "curated_tokens": curated_tokens,
                "token_reduction_pct": reduction,
                "curated_req_hits": f"{req_hits}/{len(sc['required'])}",
                "curated_forb_hits": f"{forb_hits}/{len(sc['forbidden'])}",
                "curated_prompt": curated_prompt,
                "raw_prompt": raw_prompt,
            })
            print(f"{sc['id']} | mode={mode} | lat={lat:.2f}s | raw={raw_tokens} -> cur={curated_tokens} ({reduction}%) | req={req_hits}/{len(sc['required'])} | leak={forb_hits}/{len(sc['forbidden'])}", flush=True)
    finally:
        server.terminate()
        server.wait(timeout=30)
        log_file.close()

    out = args.out
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
