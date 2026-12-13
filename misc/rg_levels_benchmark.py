"""Avg pass@1 on the 5 Reasoning Gym tasks of Frontier Learning (arXiv 2609.35426) per anchor level.

LEVELS reproduces the paper's Table 4 anchor levels (countdown, sokoban, dice,
decimal_arithmetic, largest_island). For every (task, level) we draw --n problems,
sample --n-samples completions each (thinking off), score with the dataset's own
score_answer, and save one row per problem with pass1 = mean correctness over samples.

The paper does not publish its prompt, so we use Reasoning Gym's default: system =
SYSTEM_PROMPTS["default"], user = the raw question, answer extracted from <answer></answer>.

Usage:
    python -m misc.rg_levels_benchmark
    python -m misc.rg_levels_benchmark --tasks dice --n 5 --n-samples 2
Plot with: python -m visualize.rg_levels
"""

import argparse
import json
import time
from pathlib import Path

import torch
from reasoning_gym.factory import create_dataset
from reasoning_gym.utils import SYSTEM_PROMPTS, extract_answer
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def countdown(num, mv, mt):
    lo, hi = num if isinstance(num, tuple) else (num, num)
    return dict(min_numbers=lo, max_numbers=hi, min_value=1, max_value=mv, min_target=1, max_target=mt)


def sokoban(grid, boxes, depth):
    return dict(min_w=grid, max_w=grid, min_h=grid, max_h=grid, min_boxes=boxes, max_boxes=boxes,
                max_depth=depth)


def decimal(dp, pr, t):
    return dict(min_num_decimal_places=dp, max_num_decimal_places=dp, precision=pr, min_terms=t, max_terms=t)


def island(rows, cols, isl, sz):
    return dict(min_rows=rows, max_rows=rows, min_cols=cols, max_cols=cols, min_num_islands=isl,
                max_num_islands=isl, min_island_size=sz, max_island_size=sz)


# Table 4 of the paper, levels L1..Ln in order.
LEVELS = {
    "countdown": [countdown(*a) for a in [(3, 20, 80), (3, 40, 150), ((3, 4), 60, 250), (4, 80, 350),
                                         ((4, 5), 100, 500), (5, 120, 800), ((5, 6), 150, 1200),
                                         (6, 180, 2000), (6, 220, 3500), (6, 300, 5000)]],
    "sokoban": [sokoban(*a) for a in [(6, 1, 12), (7, 1, 20), (8, 2, 30), (9, 2, 45), (8, 3, 45),
                                     (10, 4, 65), (10, 6, 80)]],
    "dice": [dict(num_dice=d, max_dice_size=f) for d in (2, 3, 4, 5) for f in (8, 10, 16, 20)],
    "decimal_arithmetic": [decimal(*a) for a in [(4, 8, 4), (4, 12, 6), (6, 12, 6), (6, 18, 10),
                                                (10, 18, 10), (10, 24, 14), (14, 18, 10), (14, 24, 18),
                                                (18, 24, 14)]],
    "largest_island": [island(*a) for a in [(8, 10, 2, 3), (9, 12, 2, 4), (10, 14, 3, 4), (11, 15, 3, 5),
                                           (12, 16, 4, 5), (13, 17, 4, 6), (14, 18, 5, 6), (15, 18, 5, 7),
                                           (15, 18, 6, 6), (15, 18, 6, 7)]],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=",".join(LEVELS))
    p.add_argument("--n", type=int, default=200, help="problems per level (paper: 200)")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--out-dir", default="/n/netscratch/dam_lab/Lab/nnayak1/rg_levels")
    p.add_argument("--dry-run", action="store_true", help="build data + prompts, check gold scores, no vLLM")
    args = p.parse_args()

    # 1) Datasets per (task, level).
    levels = []  # (task, level, cfg, ds)
    for task in args.tasks.split(","):
        for lvl, cfg in enumerate(LEVELS[task], 1):
            levels.append((task, lvl, cfg, create_dataset(task, **cfg, seed=args.seed, size=args.n)))

    # 2) Prompts (RG default system prompt, thinking off).
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts, index = [], []
    for li, (task, lvl, cfg, ds) in enumerate(levels):
        for i, ex in enumerate(ds):
            prompts.append(tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPTS["default"]},
                 {"role": "user", "content": ex["question"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
            index.append((li, i))
    for task in dict.fromkeys(t for t, *_ in levels):
        j = next(k for k, (li, _) in enumerate(index) if levels[li][0] == task)
        print(f"=== example prompt: {task} L1 (gold: {levels[index[j][0]][3][0]['answer']}) ===\n"
              f"{prompts[j]}\n=== end prompt ===")

    if args.dry_run:
        for task, lvl, cfg, ds in levels:
            gold = [ds.score_answer(extract_answer(f"<answer>{ex['answer']}</answer>"), ex) for ex in ds]
            print(f"[dry-run] {task:<18} L{lvl:<2} gold score mean={sum(gold) / len(gold):.3f}  {cfg}")
        return

    # 3) Generate.
    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
                 max_model_len=args.max_model_len, tensor_parallel_size=max(1, torch.cuda.device_count()),
                 disable_log_stats=True, enable_prefix_caching=True, seed=args.seed)
    sp = SamplingParams(n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.time()
    outs = engine.generate(prompts, sp)
    print(f"[gen] {len(prompts)} prompts x n={args.n_samples} in {time.time() - t0:.1f}s")

    # 4) Score + save.
    out_dir = Path(args.out_dir) / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w") as f:
        for (li, i), req in zip(index, outs):
            task, lvl, cfg, ds = levels[li]
            ex = ds[i]
            comps = [o.text for o in req.outputs]
            parsed = [extract_answer(c) for c in comps]
            oks = [ds.score_answer(a, ex) == 1.0 for a in parsed]
            f.write(json.dumps({"task": task, "level": lvl, "cfg": cfg, "idx": i, "question": ex["question"],
                                "gold": ex["answer"], "completions": comps, "parsed": parsed, "oks": oks,
                                "finish_reasons": [o.finish_reason for o in req.outputs],
                                "pass1": sum(oks) / len(oks)}) + "\n")
    print(f"[saved] {out_dir}/items.jsonl")


if __name__ == "__main__":
    main()
