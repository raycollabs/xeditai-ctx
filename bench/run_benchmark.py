import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from dataset import CASES, CURATOR_SCHEMA, CURATOR_SYSTEM_PROMPT

ENGINE = Path(r"D:\llama.cpp-prism\build\bin\llama-server.exe")
WEIGHTS = Path(r"D:\plans\laiampt-open-27b\weights\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
PORT = 11537
BASE_URL = f"http://127.0.0.1:{PORT}"


def estimate_tokens(text):
    return max(1, (len(text) + 3) // 4)


def serialize_turns(turns):
    return "\n".join(f"[{t['turn_id']}] {t['role']}: {t['text']}" for t in turns)


def tokenize(text):
    return re.findall(r"[a-z0-9_./:-]+", text.lower())


def bm25_cosine_select(query, turns, k=3):
    # Sample: Score 4 turns with BM25 and cosine similarity. Keep top 3 turns.
    docs = [tokenize(t["text"]) for t in turns]
    q_tokens = tokenize(query)
    n_docs = len(docs)
    if n_docs <= k:
        return list(turns)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    df = {}
    for d in docs:
        for term in set(d):
            df[term] = df.get(term, 0) + 1
    idf = {term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()}
    bm25_scores = []
    k1 = 1.5
    b = 0.75
    for d in docs:
        tf = {}
        for term in d:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        dl = len(d)
        for term in q_tokens:
            if term in tf:
                f = tf[term]
                score += idf.get(term, 0.0) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        bm25_scores.append(score)

    def tfidf_vec(tokens):
        tf = {}
        for term in tokens:
            tf[term] = tf.get(term, 0) + 1
        return {term: count * idf.get(term, 1.0) for term, count in tf.items()}

    q_vec = tfidf_vec(q_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    cos_scores = []
    for d in docs:
        d_vec = tfidf_vec(d)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        cos_scores.append(dot / (q_norm * d_norm))

    max_bm25 = max(bm25_scores) or 1.0
    combined = [
        (0.6 * (bm25_scores[i] / max_bm25) + 0.4 * cos_scores[i], turns[i]["turn_id"], turns[i])
        for i in range(n_docs)
    ]
    top = sorted(combined, key=lambda x: (-x[0], x[1]))[:k]
    top_ids = {item[1] for item in top}
    return [t for t in turns if t["turn_id"] in top_ids]


def validate_schema(obj):
    if not isinstance(obj, dict):
        return False
    required = ("selected_turn_ids", "preserved_identifiers", "negative_constraints", "curated_brief")
    if set(obj.keys()) != set(required):
        return False
    if not isinstance(obj["selected_turn_ids"], list) or not all(isinstance(x, int) for x in obj["selected_turn_ids"]):
        return False
    if not isinstance(obj["preserved_identifiers"], list) or not all(isinstance(x, str) for x in obj["preserved_identifiers"]):
        return False
    if not isinstance(obj["negative_constraints"], list) or not all(isinstance(x, str) for x in obj["negative_constraints"]):
        return False
    if not isinstance(obj["curated_brief"], str):
        return False
    return True


def evaluate_context(case, curated_text, raw_tokens, curated_tokens, latency_s, schema_valid):
    lower_ctx = curated_text.lower()
    req_ids = case["gold"]["required_identifiers"]
    id_hits = sum(1 for ident in req_ids if ident.lower() in lower_ctx)
    id_recall = id_hits / len(req_ids) if req_ids else 1.0

    neg_cons = case["gold"]["negative_constraints"]
    neg_hits = sum(1 for nc in neg_cons if nc.lower() in lower_ctx)
    neg_recall = neg_hits / len(neg_cons) if neg_cons else 1.0

    checks = case["gold"]["downstream_checks"]
    downstream_ok = all(all(term.lower() in lower_ctx for term in group) for group in checks)

    forbidden = case["gold"].get("forbidden_identifiers", [])
    leak_hits = sum(1 for item in forbidden if item.lower() in lower_ctx)
    leak_rate = (leak_hits / len(forbidden)) if forbidden else 0.0

    token_reduction = 1.0 - (curated_tokens / raw_tokens)
    return {
        "case_id": case["id"],
        "schema_valid": schema_valid,
        "identifier_recall": id_recall,
        "negative_constraint_recall": neg_recall,
        "cross_goal_leak": leak_rate,
        "has_forbidden": bool(forbidden),
        "token_reduction": token_reduction,
        "raw_tokens": raw_tokens,
        "curated_tokens": curated_tokens,
        "latency_s": latency_s,
        "downstream_correct": downstream_ok,
    }


def call_curator(case):
    payload = {"query": case["query"], "turns": case["turns"]}
    body = {
        "model": "xeditai-ctx",
        "messages": [
            {"role": "system", "content": CURATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_tokens": 512,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "context_curation", "strict": True, "schema": CURATOR_SCHEMA},
        },
    }
    t0 = time.monotonic()
    req = Request(BASE_URL + "/v1/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as resp:
        res = json.load(resp)
    elapsed = time.monotonic() - t0
    raw_content = res["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(raw_content)
        valid = validate_schema(parsed)
    except json.JSONDecodeError:
        parsed = None
        valid = False
    if valid:
        brief = parsed["curated_brief"].strip()
        lower_brief = brief.lower()
        missing_ids = [item for item in parsed["preserved_identifiers"] if item.lower() not in lower_brief]
        missing_cons = [item for item in parsed["negative_constraints"] if item.lower() not in lower_brief]
        parts = [brief]
        if missing_ids:
            parts.append("Identifiers: " + ", ".join(missing_ids))
        if missing_cons:
            parts.append("Constraints: " + "; ".join(missing_cons))
        curated_text = "\n".join(parts)
    else:
        curated_text = raw_content
    return curated_text, elapsed, valid, parsed


def aggregate(arm_name, rows):
    n = len(rows)
    leak_rows = [r for r in rows if r.get("has_forbidden")]
    leak_pct = round(100.0 * sum(r["cross_goal_leak"] for r in leak_rows) / len(leak_rows), 1) if leak_rows else 0.0
    return {
        "arm": arm_name,
        "cases": n,
        "schema_validity_pct": round(100.0 * sum(1 for r in rows if r["schema_valid"]) / n, 1),
        "identifier_recall_pct": round(100.0 * sum(r["identifier_recall"] for r in rows) / n, 1),
        "negative_constraint_recall_pct": round(100.0 * sum(r["negative_constraint_recall"] for r in rows) / n, 1),
        "cross_goal_leak_pct": leak_pct,
        "token_reduction_pct": round(100.0 * sum(r["token_reduction"] for r in rows) / n, 1),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 3),
        "downstream_correctness_pct": round(100.0 * sum(1 for r in rows if r["downstream_correct"]) / n, 1),
        "per_case": rows,
    }


def start_server(adapter_gguf):
    (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    (ROOT / "cuda-cache").mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "0,1",
        "TMP": str(ROOT / "tmp"),
        "TEMP": str(ROOT / "tmp"),
        "CUDA_CACHE_PATH": str(ROOT / "cuda-cache"),
    }
    options = [
        str(ENGINE),
        "-m",
        str(WEIGHTS),
        "--alias",
        "xeditai-ctx",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "-c",
        "8192",
        "-np",
        "1",
        "-ngl",
        "99",
        "--split-mode",
        "layer",
        "--tensor-split",
        "0.45,0.55",
        "--reasoning",
        "off",
        "--min-p",
        "0",
    ]
    if adapter_gguf:
        options += ["--lora", str(adapter_gguf.resolve(strict=True)), "--lora-init-without-apply"]
    log_file = (ROOT / "bench" / "bench_server.log").open("wb")
    server = subprocess.Popen(options, env=env, stdout=log_file, stderr=log_file, creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(300):
        if server.poll() is not None:
            log_file.close()
            raise RuntimeError("llama-server exited during startup")
        try:
            with urlopen(BASE_URL + "/health", timeout=2):
                return server, log_file
        except URLError:
            time.sleep(1)
    server.terminate()
    server.wait(timeout=30)
    log_file.close()
    raise TimeoutError("llama-server startup timeout")


def write_markdown(summary_rows, output_md):
    lines = [
        "# xeditai-ctx Benchmark Results",
        "",
        "## Overall (All Eval Cases)",
        "",
        "| Configuration | Schema Valid (%) | Identifier Recall (%) | Neg-Constraint Recall (%) | Cross-Goal Leak (%) | Token Reduction (%) | Avg Latency (s) | Downstream Correct (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['arm']} | {row['schema_validity_pct']} | {row['identifier_recall_pct']} | "
            f"{row['negative_constraint_recall_pct']} | {row['cross_goal_leak_pct']} | {row['token_reduction_pct']} | "
            f"{row['avg_latency_s']} | {row['downstream_correctness_pct']} |"
        )
    long_rows = [aggregate(row["arm"], [r for r in row["per_case"] if r["raw_tokens"] >= 500]) for row in summary_rows if any(r["raw_tokens"] >= 500 for r in row["per_case"])]
    if long_rows:
        lines.extend([
            "",
            "## Long-History Subset (52-Turn Cases, raw_tokens >= 500)",
            "",
            "| Configuration | Schema Valid (%) | Identifier Recall (%) | Neg-Constraint Recall (%) | Token Reduction (%) | Avg Latency (s) | Downstream Correct (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in long_rows:
            lines.append(
                f"| {row['arm']} | {row['schema_validity_pct']} | {row['identifier_recall_pct']} | "
                f"{row['negative_constraint_recall_pct']} | {row['token_reduction_pct']} | "
                f"{row['avg_latency_s']} | {row['downstream_correctness_pct']} |"
            )
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=ROOT / "xeditai-ctx-v1-lora.gguf")
    parser.add_argument("--split", choices=("eval", "all"), default="eval")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    eval_cases = CASES if args.split == "all" else [c for c in CASES if c["split"] == "eval"]
    summaries = []

    raw_rows = []
    slide_rows = []
    hybrid_rows = []
    for case in eval_cases:
        raw_text = serialize_turns(case["turns"])
        raw_tokens = estimate_tokens(raw_text)
        raw_rows.append(evaluate_context(case, raw_text, raw_tokens, raw_tokens, 0.0, True))

        t0 = time.monotonic()
        slide_text = serialize_turns(case["turns"][-args.k :])
        slide_lat = time.monotonic() - t0
        slide_rows.append(evaluate_context(case, slide_text, raw_tokens, estimate_tokens(slide_text), slide_lat, True))

        t1 = time.monotonic()
        hybrid_turns = bm25_cosine_select(case["query"], case["turns"], k=args.k)
        hybrid_text = serialize_turns(hybrid_turns)
        hybrid_lat = time.monotonic() - t1
        hybrid_rows.append(evaluate_context(case, hybrid_text, raw_tokens, estimate_tokens(hybrid_text), hybrid_lat, True))

    summaries.append(aggregate("1. Full raw history", raw_rows))
    summaries.append(aggregate(f"2. Sliding window (last {args.k})", slide_rows))
    summaries.append(aggregate(f"3. Hybrid BM25 + cosine (top {args.k})", hybrid_rows))

    adapter_path = args.adapter if args.adapter.exists() else None
    server, log_file = start_server(adapter_path)
    try:
        stock_rows = []
        for case in eval_cases:
            raw_tokens = estimate_tokens(serialize_turns(case["turns"]))
            curated_text, lat, valid, _parsed = call_curator(case)
            stock_rows.append(evaluate_context(case, curated_text, raw_tokens, estimate_tokens(curated_text), lat, valid))
        summaries.append(aggregate("4. Stock Ternary Bonsai 2.5 27B (GPU 0)", stock_rows))

        if adapter_path:
            req = Request(BASE_URL + "/lora-adapters", b'[{"id":0,"scale":1.0}]', {"Content-Type": "application/json"})
            with urlopen(req, timeout=30) as resp:
                lora_status = json.load(resp)
            print(json.dumps({"loraApplied": lora_status}), flush=True)
            tuned_rows = []
            for case in eval_cases:
                raw_tokens = estimate_tokens(serialize_turns(case["turns"]))
                curated_text, lat, valid, _parsed = call_curator(case)
                tuned_rows.append(evaluate_context(case, curated_text, raw_tokens, estimate_tokens(curated_text), lat, valid))
            summaries.append(aggregate("5. xeditai-ctx LoRA (GPU 0)", tuned_rows))
    finally:
        server.terminate()
        server.wait(timeout=30)
        log_file.close()

    results_json = ROOT / "bench" / "results.json"
    results_md = ROOT / "bench" / "RESULTS.md"
    results_json.write_text(json.dumps({"split": args.split, "summary": summaries}, indent=2) + "\n", encoding="utf-8")
    write_markdown(summaries, results_md)
    print(results_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
