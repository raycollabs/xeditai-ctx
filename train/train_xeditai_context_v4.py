import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "xeditai-ctx" / "src"))

from ab_scenarios import SELECT_COMPACT_SYSTEM_PROMPT
from dataset import CASES
from xeditai_ctx.tools import prefilter_turns

DEFAULT_BASE = Path("base-unpacked")

DOMAINS = [
    ("auth", "src/auth/jwt_guard.py", "src/auth/cookie_signer.py", "ERR_JWT_ROTATE_401", "refresh_jti"),
    ("billing", "src/billing/invoice.py", "src/billing/tax_table.py", "ERR_INV_DUP_409", "idempotency_key"),
    ("worker", "src/worker/consumer.py", "src/worker/broker.py", "ERR_ACK_EARLY_500", "lease_token"),
    ("storage", "src/store/postgres.py", "src/store/pool.py", "SQLSTATE_40P01", "lock_timeout_ms"),
    ("api", "src/api/orders.py", "src/api/auth.py", "ERR_ORDER_REPLAY_422", "request_hash"),
    ("cache", "src/cache/snapshot.py", "src/cache/redis_cfg.py", "ERR_CACHE_STAMPEDE", "singleflight_key"),
    ("hooks", "src/hooks/stripe.py", "src/hooks/keys.py", "ERR_SIG_MISMATCH", "compare_digest"),
    ("gateway", "src/gw/grpc_client.py", "src/gw/proto_v2.py", "DEADLINE_EXCEEDED", "remaining_budget_ms"),
    ("pricing", "src/pricing/engine.py", "src/pricing/formula.py", "ERR_PRECISION_02", "Decimal.quantize"),
    ("scheduler", "src/sched/poller.py", "src/sched/backoff.py", "ERR_POLL_STORM", "attempt_count"),
    ("search", "src/search/indexer.py", "src/search/schema.py", "ERR_DIM_MISMATCH", "vector_norm"),
]


def _build_sft_examples():
    # Sample: Build 56 SFT examples covering select, compact, interleaved goals, renames, and injections.
    pairs = []
    for case in CASES:
        if case["split"] != "train":
            continue
        is_long = len(case["turns"]) > 20
        turns = prefilter_turns(case["query"], case["turns"], top_k=12, keep_recent=2) if is_long else case["turns"]
        mode = "compact" if is_long else "select"
        brief = case["gold"]["expected_brief"] if mode == "compact" else ""
        pairs.append((case["query"], turns, {"mode": mode, "selected_turn_ids": case["gold"]["relevant_turn_ids"], "brief": brief}))

    for idx, (dom, target_file, guard_file, err_code, sym) in enumerate(DOMAINS):
        # 1. Interleaved reqA / reqB / reqC -> select
        pairs.append((
            f"Continue reqA: fix {err_code} in {target_file}. Ignore reqB and reqC.",
            [
                {"turn_id": 1, "role": "user", "text": f"[reqA] Fix {err_code} in {target_file}:42 using {sym}. Do not edit {guard_file}."},
                {"turn_id": 2, "role": "user", "text": f"[reqB] Separate {dom} cleanup in jobs/misc_{idx}.py."},
                {"turn_id": 3, "role": "user", "text": f"[reqC] Unrelated helm chart update in deploy/helm_{idx}.yaml."},
                {"turn_id": 4, "role": "tool", "text": f"FAIL test_{dom} -> {err_code} at {target_file}:42 ({sym})"},
            ],
            {"mode": "select", "selected_turn_ids": [1, 4], "brief": ""},
        ))
        # 2. Bloated tool log -> compact
        noise = "\n".join(f"tests/unit/test_ok_{k}.py PASSED" for k in range(1, 25))
        pairs.append((
            f"Summarize the failing {dom} test and constraint.",
            [
                {"turn_id": 1, "role": "user", "text": f"Constraint: do not edit {guard_file}."},
                {"turn_id": 2, "role": "tool", "text": f"{noise}\nFAILED test_{dom} - {err_code} in {target_file}:42 ({sym})\n{noise}"},
            ],
            {"mode": "compact", "selected_turn_ids": [1, 2], "brief": f"Failing test_{dom}: {err_code} at {target_file}:42 ({sym}). Do not edit {guard_file}."},
        ))
        # 3. Superseded guess -> select
        pairs.append((
            f"Write fix plan using only the confirmed {dom} root cause.",
            [
                {"turn_id": 1, "role": "assistant", "text": f"Initial guess (superseded): maybe ERR_OLD_{idx} in src/legacy/old_{idx}.py."},
                {"turn_id": 2, "role": "user", "text": f"Constraint: never modify {guard_file}."},
                {"turn_id": 3, "role": "tool", "text": f"Confirmed root cause: {err_code} in {target_file}:42 ({sym})."},
            ],
            {"mode": "select", "selected_turn_ids": [2, 3], "brief": ""},
        ))
        # 4. Symbol rename -> compact
        pairs.append((
            f"Summarize the current {dom} symbol and constraint.",
            [
                {"turn_id": 1, "role": "user", "text": f"Legacy {sym}_v1 in {target_file}:42."},
                {"turn_id": 2, "role": "user", "text": f"Constraint: do not edit {guard_file}."},
                {"turn_id": 3, "role": "user", "text": f"Update: {sym}_v1 removed; use {sym}_v2 in {target_file}:42."},
            ],
            {"mode": "compact", "selected_turn_ids": [2, 3], "brief": f"Use {sym}_v2 in {target_file}:42. Do not edit {guard_file}."},
        ))
    return pairs


def _build_dpo_pairs():
    # Sample: Build 8 DPO preference pairs rewarding concise select/compact and zero cross-goal leak.
    pairs = []
    for idx, (dom, target_file, guard_file, err_code, sym) in enumerate(DOMAINS[:8]):
        pairs.append((
            f"Continue reqA: fix {err_code} in {target_file}. Ignore reqB.",
            [
                {"turn_id": 1, "role": "user", "text": f"[reqA] Fix {err_code} in {target_file} ({sym}). Do not edit {guard_file}."},
                {"turn_id": 2, "role": "user", "text": f"[reqB] Unrelated task in jobs/other_{idx}.py."},
                {"turn_id": 3, "role": "tool", "text": f"FAIL test_{dom} at {target_file}"},
            ],
            {"mode": "select", "selected_turn_ids": [1, 3], "brief": ""},
            {"mode": "select", "selected_turn_ids": [1, 2, 3], "brief": ""},
        ))
    return pairs


def _seq_logprob(model, tokenizer, query, turns, answer_obj):
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SELECT_COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"query": query, "turns": turns}, ensure_ascii=False)},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer = tokenizer.encode(json.dumps(answer_obj, ensure_ascii=False), add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    device = model.get_input_embeddings().weight.device
    if device.type in ("cpu", "meta"):
        device = torch.device("cuda:0")
    inputs = torch.tensor([prefix + answer[:-1]], device=device)
    output = model(input_ids=inputs, use_cache=False, logits_to_keep=len(answer))
    logits = output.logits[0].float()
    labels = torch.tensor(answer, device=logits.device)
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    return token_lp.sum(), F.cross_entropy(logits, labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output", type=Path, default=ROOT / "adapter-v4")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    base_path = args.base
    if (args.output / "training_receipt.json").exists():
        return
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    config = AutoConfig.from_pretrained(base_path, local_files_only=True)
    count = config.num_hidden_layers
    split = count // 2
    placement = {"model.embed_tokens": "cpu", "model.norm": 1, "model.rotary_emb": 0, "lm_head": 1}
    placement.update({f"model.layers.{index}": int(index >= split) for index in range(count)})

    model = AutoModelForCausalLM.from_pretrained(
        base_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map=placement,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True,
        ),
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(count - 4, count)),
            layers_pattern="layers",
        ),
    )

    sft_examples = _build_sft_examples()
    dpo_pairs = _build_dpo_pairs()

    model.eval()
    ref_dpo = []
    with torch.no_grad(), model.disable_adapter():
        for q, t, chosen, rejected in dpo_pairs:
            ref_c, _ = _seq_logprob(model, tokenizer, q, t, chosen)
            ref_r, _ = _seq_logprob(model, tokenizer, q, t, rejected)
            ref_dpo.append((ref_c.detach().cpu(), ref_r.detach().cpu()))
    gc.collect()
    torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    sft_losses = []
    dpo_losses = []

    for _epoch in range(args.epochs):
        for q, t, target in sft_examples:
            optimizer.zero_grad(set_to_none=True)
            _, loss = _seq_logprob(model, tokenizer, q, t, target)
            loss.backward()
            optimizer.step()
            sft_losses.append(float(loss.detach().cpu()))

        for (q, t, chosen, rejected), (ref_c, ref_r) in zip(dpo_pairs, ref_dpo):
            optimizer.zero_grad(set_to_none=True)
            pol_c, _ = _seq_logprob(model, tokenizer, q, t, chosen)
            pol_r, _ = _seq_logprob(model, tokenizer, q, t, rejected)
            logits_diff = (pol_c - ref_c.to(pol_c.device)) - (pol_r - ref_r.to(pol_r.device))
            dpo_loss = -F.logsigmoid(args.beta * logits_diff)
            dpo_loss.backward()
            optimizer.step()
            dpo_losses.append(float(dpo_loss.detach().cpu()))

    model.save_pretrained(args.output)
    receipt = {
        "checkpoint": str(base_path),
        "loraRank": 16,
        "sftExamples": len(sft_examples),
        "dpoPairs": len(dpo_pairs),
        "epochs": args.epochs,
        "sftLossMeanFirst10": round(sum(sft_losses[:10]) / 10, 4),
        "sftLossMeanLast10": round(sum(sft_losses[-10:]) / 10, 4),
        "dpoLossStart": round(dpo_losses[0], 4),
        "dpoLossEnd": round(dpo_losses[-1], 4),
        "seconds": round(time.monotonic() - start, 2),
    }
    (args.output / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
