import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "xeditai-ctx" / "src"))

from run_24_comparison import _build_24_scenarios
from run_ab_suite import call_select_compact
from run_benchmark import estimate_tokens, serialize_turns, start_server
from xeditai_ctx.tools import prefilter_turns, sanitize_tool_text

TARGET_IDS = (
    "sc01_interleaved_goals",
    "sc03_bloated_tool_log",
    "sc04_long_distance_constraint",
    "sc08_120turn_two_stage_funnel",
    "sc23_120turn_snapshot",
    "sc24_120turn_redact",
)


def _run_curator_pass(scenarios, adapter_path):
    # Sample: Start one llama-server process, curate all scenarios, then terminate cleanly.
    server, log_file = start_server(adapter_path)
    out = {}
    try:
        for sc in scenarios:
            sanitized = [
                {**t, "text": sanitize_tool_text(t["text"]) if t.get("role") == "tool" else t["text"]}
                for t in sc["turns"]
            ]
            cands = prefilter_turns(sc["final_prompt"], sanitized, top_k=12, keep_recent=2)
            ctx, lat, mode, valid, sel_ids = call_select_compact(cands, sc["final_prompt"])
            prompt = f"Curated context:\n{ctx}\n\nCurrent prompt:\n{sc['final_prompt']}"
            out[sc["id"]] = {
                "mode": mode,
                "valid": valid,
                "selected_turn_ids": sel_ids,
                "latency_s": round(lat, 3),
                "tokens": estimate_tokens(prompt),
                "prompt": prompt,
            }
    finally:
        server.terminate()
        server.wait(timeout=30)
        log_file.close()
        time.sleep(2)
    return out


def main():
    all_sc = {sc["id"]: sc for sc in _build_24_scenarios()}
    scenarios = [all_sc[sid] for sid in TARGET_IDS]

    print("Running Pass 1: Stock Ternary Bonsai 2.5 (no LoRA)...", flush=True)
    stock = _run_curator_pass(scenarios, None)

    print("Running Pass 2: xeditai-ctx-v4 (separate server with LoRA)...", flush=True)
    v4 = _run_curator_pass(scenarios, ROOT / "xeditai-ctx-v4-lora.gguf")

    bundle = []
    for sc in scenarios:
        sid = sc["id"]
        raw_prompt = f"{serialize_turns(sc['turns'])}\n\n{sc['final_prompt']}"
        bundle.append({
            "id": sid,
            "required": sc["required"],
            "forbidden": sc["forbidden"],
            "raw_tokens": estimate_tokens(raw_prompt),
            "raw_prompt": raw_prompt,
            "stock": stock[sid],
            "v4": v4[sid],
        })
        print(
            f"{sid} | raw={estimate_tokens(raw_prompt)} | "
            f"stock={stock[sid]['tokens']} ({stock[sid]['latency_s']}s) | "
            f"v4={v4[sid]['tokens']} ({v4[sid]['latency_s']}s)",
            flush=True,
        )

    out_path = ROOT / "bench" / "three_way_prompts.json"
    out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
