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

from dataset import CASES, CURATOR_SYSTEM_PROMPT

BASE_UNPACKED = Path(r"D:\plans\laiampt-open-27b\base-unpacked")
TRAIN_CASES = [case for case in CASES if case["split"] == "train"]
EVAL_CASES = [case for case in CASES if case["split"] == "eval"]


def format_row(case):
    # Sample: Convert case into user payload and target JSON dict.
    payload = {"query": case["query"], "turns": case["turns"]}
    expected = {
        "selected_turn_ids": case["gold"]["relevant_turn_ids"],
        "preserved_identifiers": case["gold"]["required_identifiers"],
        "negative_constraints": case["gold"]["negative_constraints"],
        "curated_brief": case["gold"]["expected_brief"],
    }
    return payload, expected


def run_example(model, tokenizer, case):
    payload, expected = format_row(case)
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": CURATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer = tokenizer.encode(json.dumps(expected, ensure_ascii=False), add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    device = model.get_input_embeddings().weight.device
    if device.type in ("cpu", "meta"):
        device = torch.device("cuda:0")
    inputs = torch.tensor([prefix + answer[:-1]], device=device)
    output = model(input_ids=inputs, use_cache=False, logits_to_keep=len(answer))
    labels = torch.tensor(answer, device=output.logits.device)
    return F.cross_entropy(output.logits[0].float(), labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "adapter-v1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4e-5)
    args = parser.parse_args()
    if (args.output / "training_receipt.json").exists():
        return
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(42)
    devices = {
        index: max(1, int(torch.cuda.mem_get_info(index)[0] / 2**20) - 1400)
        for index in range(torch.cuda.device_count())
    }
    if len(devices) != 2:
        raise RuntimeError("This training configuration requires two GPUs")
    memory = {index: f"{limit}MiB" for index, limit in devices.items()}
    print(json.dumps({"gpuBudget": memory}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_UNPACKED, local_files_only=True)
    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_UNPACKED,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="balanced",
            max_memory=memory,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
        if any(device in ("cpu", "disk") for device in model.hf_device_map.values()):
            model = None
    except (ValueError, torch.OutOfMemoryError) as error:
        print(json.dumps({"balancedPlacementFailed": str(error)}), flush=True)
    if model is None:
        gc.collect()
        torch.cuda.empty_cache()
        config = AutoConfig.from_pretrained(BASE_UNPACKED, local_files_only=True)
        count = config.num_hidden_layers
        split = count * 9 // 16
        placement = {"model.embed_tokens": "cpu", "model.norm": 1, "model.rotary_emb": 0, "lm_head": 1}
        placement.update({f"model.layers.{index}": int(index >= split) for index in range(count)})
        print(json.dumps({"cpuEmbeddingPlacement": placement}), flush=True)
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
    layers = model.config.num_hidden_layers
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(layers - 4, layers)),
            layers_pattern="layers",
        ),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        foreach=False,
    )
    model.eval()
    with torch.no_grad():
        before = [run_example(model, tokenizer, case).item() for case in EVAL_CASES]
    print(json.dumps({"evalBefore": before}), flush=True)
    model.train()
    losses = []
    for _epoch in range(args.epochs):
        for case in TRAIN_CASES:
            optimizer.zero_grad(set_to_none=True)
            loss = run_example(model, tokenizer, case)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            print(json.dumps({"step": len(losses), "case": case["id"], "loss": round(losses[-1], 4)}), flush=True)
    model.eval()
    with torch.no_grad():
        after = [run_example(model, tokenizer, case).item() for case in EVAL_CASES]
    model.save_pretrained(args.output)
    evidence = {
        "checkpoint": str(BASE_UNPACKED),
        "deviceMap": model.hf_device_map,
        "epochs": args.epochs,
        "trainExamples": len(TRAIN_CASES),
        "evalExamples": len(EVAL_CASES),
        "trainLoss": losses,
        "evalBefore": before,
        "evalAfter": after,
        "meanEvalBefore": sum(before) / len(before),
        "meanEvalAfter": sum(after) / len(after),
        "seconds": time.monotonic() - start,
        "peakAllocatedBytes": [torch.cuda.max_memory_allocated(index) for index in devices],
    }
    (args.output / "training_receipt.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
