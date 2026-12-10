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

BASE_UNPACKED = Path(r"D:\plans\laiampt-open-27b\base-unpacked")


def _build_sft_examples():
    # Sample: Convert train cases into Select/Compact supervision pairs.
    pairs = []
    for case in CASES:
        if case["split"] != "train":
            continue
        is_long = len(case["turns"]) > 20
        turns = prefilter_turns(case["query"], case["turns"], top_k=12, keep_recent=2) if is_long else case["turns"]
        mode = "compact" if is_long else "select"
        brief = case["gold"]["expected_brief"] if mode == "compact" else ""
        target = {
            "mode": mode,
            "selected_turn_ids": case["gold"]["relevant_turn_ids"],
            "brief": brief,
        }
        pairs.append((case["query"], turns, target))

    pairs.append((
        "Fix webhook check in src/hooks/stripe.py preserving constraints.",
        [
            {"turn_id": 1, "role": "user", "text": "Fix ERR_STRIPE_SIG in src/hooks/stripe.py:19. Do not edit src/hooks/keys.py."},
            {"turn_id": 2, "role": "tool", "text": "FAIL test_sig at src/hooks/stripe.py:19"},
        ],
        {"mode": "select", "selected_turn_ids": [1, 2], "brief": ""},
    ))
    pairs.append((
        "Back to reqA: summarize the current symbol and constraint.",
        [
            {"turn_id": 1, "role": "user", "text": "[reqA] Use legacy calc_v1(x) in src/calc.py:10."},
            {"turn_id": 2, "role": "user", "text": "[reqB] Unrelated: edit deploy/helm.yaml for TLS."},
            {"turn_id": 3, "role": "user", "text": "[reqA] Constraint: do not edit src/ledger.py."},
            {"turn_id": 4, "role": "user", "text": "[reqA] Update: replaced by calc_v2(x, cc) in src/calc.py:10."},
        ],
        {"mode": "compact", "selected_turn_ids": [3, 4], "brief": "Use calc_v2(x, cc) in src/calc.py:10. Do not edit src/ledger.py."},
    ))
    return pairs


def _build_dpo_pairs():
    # Sample: Build (query, turns, chosen_json, rejected_json) pairs rewarding brevity and zero leak.
    return [
        (
            "Back to reqA: fix OAuth callback without touching reqB.",
            [
                {"turn_id": 1, "role": "user", "text": "[reqA] Fix ERR_OAUTH in src/auth/cb.py:10. Do not edit src/auth/pkce.py."},
                {"turn_id": 2, "role": "user", "text": "[reqB] Fix ERR_CSV in jobs/csv.py:20."},
                {"turn_id": 3, "role": "user", "text": "[reqA] Use secrets.compare_digest."},
            ],
            {"mode": "select", "selected_turn_ids": [1, 3], "brief": ""},
            {"mode": "select", "selected_turn_ids": [1, 2, 3], "brief": ""},
        ),
        (
            "Summarize the failing test and constraint from the log.",
            [
                {"turn_id": 1, "role": "user", "text": "Constraint: do not edit src/auth/cookie.py."},
                {"turn_id": 2, "role": "tool", "text": "noise1\nnoise2\nFAILED test_rot ERR_REUSE in src/auth/rot.py:7\nnoise3"},
            ],
            {"mode": "compact", "selected_turn_ids": [1, 2], "brief": "Failing test_rot: ERR_REUSE at src/auth/rot.py:7. Do not edit src/auth/cookie.py."},
            {"mode": "select", "selected_turn_ids": [1, 2], "brief": ""},
        ),
        (
            "Use only the current symbol name and constraints.",
            [
                {"turn_id": 1, "role": "user", "text": "Legacy fn_v1 in src/a.py."},
                {"turn_id": 2, "role": "user", "text": "Constraint: do not edit src/b.py."},
                {"turn_id": 3, "role": "user", "text": "Update: use fn_v2(x) in src/a.py."},
            ],
            {"mode": "compact", "selected_turn_ids": [2, 3], "brief": "Use fn_v2(x) in src/a.py. Do not edit src/b.py."},
            {"mode": "select", "selected_turn_ids": [1, 2, 3], "brief": ""},
        ),
    ]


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
    parser.add_argument("--output", type=Path, default=ROOT / "adapter-v3")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    if (args.output / "training_receipt.json").exists():
        return
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(BASE_UNPACKED, local_files_only=True)
    config = AutoConfig.from_pretrained(BASE_UNPACKED, local_files_only=True)
    count = config.num_hidden_layers
    split = count // 2
    placement = {"model.embed_tokens": "cpu", "model.norm": 1, "model.rotary_emb": 0, "lm_head": 1}
    placement.update({f"model.layers.{index}": int(index >= split) for index in range(count)})

    model = AutoModelForCausalLM.from_pretrained(
        BASE_UNPACKED,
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
            r=8,
            lora_alpha=16,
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
        "checkpoint": str(BASE_UNPACKED),
        "sftExamples": len(sft_examples),
        "dpoPairs": len(dpo_pairs),
        "epochs": args.epochs,
        "sftLossStart": round(sft_losses[0], 4),
        "sftLossEnd": round(sft_losses[-1], 4),
        "dpoLossStart": round(dpo_losses[0], 4),
        "dpoLossEnd": round(dpo_losses[-1], 4),
        "seconds": round(time.monotonic() - start, 2),
    }
    (args.output / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
