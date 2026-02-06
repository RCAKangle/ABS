# scripts/run_baseline_humaneval.py
# Generate greedy completions for HumanEval using a HF causal LM.
# English comments required for code.

from __future__ import annotations
import argparse
import os
from typing import Dict, Any, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# EvalPlus data loader API differs across versions.
# Newer versions expose get_human_eval_plus; older versions may have get_human_eval.
try:
    from evalplus.data import get_human_eval_plus as _get_humaneval  # type: ignore
except Exception:
    from evalplus.data import get_human_eval as _get_humaneval  # type: ignore

# write_jsonl is stable in evalplus.data
from evalplus.data import write_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--out_jsonl", type=str, required=True)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    # HumanEval problems: dict(task_id -> {prompt, entry_point, ...})
    problems: Dict[str, Dict[str, Any]] = _get_humaneval()

    samples: List[Dict[str, Any]] = []
    for task_id, prob in problems.items():
        prompt = prob["prompt"]

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        gen = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=(args.temperature > 0),
            temperature=args.temperature if args.temperature > 0 else None,
            top_p=args.top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
        decoded = tokenizer.decode(gen[0], skip_special_tokens=True)

        # EvalPlus expects: {"task_id": ..., "completion": ...}
        completion = decoded[len(prompt):] if decoded.startswith(prompt) else decoded
        samples.append({"task_id": task_id, "completion": completion})

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    write_jsonl(args.out_jsonl, samples)
    print(f"Wrote {len(samples)} samples to {args.out_jsonl}")


if __name__ == "__main__":
    main()
