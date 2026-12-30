"""pass@1 / pass@8 on all Reasoning Gym tasks at every curriculum level (thinking off).

Difficulty = each task's own RG curriculum: for global level l = 0..L-1 (L = longest attribute
level list) we set curriculum.set_global_level(l) and draw --n problems from
curriculum.generate_configuration(). Tasks without a curriculum (acre, gsm_symbolic,
list_functions) run once at their default config as level 0. `composite` is skipped.

Tasks are split into --num-shards shards balanced by level count; this process runs one shard.
Prompt/scoring as misc/rg_levels_benchmark.py: system = SYSTEM_PROMPTS["default"], user = question,
answer from <answer></answer>, ok = score_answer(...) == 1.0.

Usage:
    python -m misc.rg_all_benchmark --model Qwen/Qwen3-4B --shard 0
    python -m misc.rg_all_benchmark --model Qwen/Qwen3-4B --dry-run   # all shards, no vLLM
Summaries: python -m misc.rg_all_hard ; plot: python -m visualize.rg_all
"""

import argparse
import json
import time
from pathlib import Path

from reasoning_gym.factory import CURRICULA, DATASETS, create_curriculum, create_dataset
from reasoning_gym.utils import SYSTEM_PROMPTS, extract_answer


def num_levels(task):
    if task not in CURRICULA:
        return 1
    return max(len(a.levels) for a in create_curriculum(task).attributes.values())


def shards(num_shards):
    """Greedy balance of tasks over shards by level count (deterministic)."""
    tasks = sorted((t for t in DATASETS if t != "composite"), key=lambda t: (-num_levels(t), t))
    out, load = [[] for _ in range(num_shards)], [0] * num_shards
    for t in tasks:
        s = load.index(min(load))
        out[s].append(t)
        load[s] += num_levels(t)
    return out


def materialize(task, lvl, ds):
    """Items are generated lazily; drop the ones whose generator fails (some high curriculum levels)."""
    exs = []
    for i in range(len(ds)):
        try:
            exs.append((i, ds[i]))
        except Exception as e:
            print(f"[skip] {task} L{lvl} item {i}: {type(e).__name__}: {e}")
    return exs


def build(task, n, seed):
    """[(level, cfg_dict, ds, [(idx, example)])] for every curriculum level of task."""
    if task not in CURRICULA:
        ds = create_dataset(task, seed=seed, size=n)
        return [(0, {}, ds, materialize(task, 0, ds))]
    cur, res = create_curriculum(task), []
    for lvl in range(num_levels(task)):
        cur.set_global_level(lvl)
        try:  # some RG curricula emit configs their own validate() rejects at high levels
            cfg = cur.generate_configuration({"seed": seed, "size": n})
            ds = DATASETS[task][0](config=cfg)
        except Exception as e:
            print(f"[skip] {task} L{lvl}: {type(e).__name__}: {e}")
            continue
        exs = materialize(task, lvl, ds)
        if exs:
            res.append((lvl, {k: v for k, v in vars(cfg).items() if k not in ("seed", "size")}, ds, exs))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=15)
    p.add_argument("--n", type=int, default=50, help="problems per (task, level)")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--out-dir", default="/n/netscratch/dam_lab/Lab/nnayak1/rg_all")
    p.add_argument("--dry-run", action="store_true",
                   help="all shards: build data, print one prompt per task, check gold scores; no vLLM")
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)

    def render(q):
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPTS["default"]}, {"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    all_shards = shards(args.num_shards)
    if args.dry_run:
        for s, ts in enumerate(all_shards):
            print(f"[shard {s:2d}] levels={sum(map(num_levels, ts)):3d} tasks={ts}")
        for task in sorted(t for ts in all_shards for t in ts):
            t0 = time.time()
            levels = build(task, args.n, args.seed)
            gold = [[ds.score_answer(extract_answer(f"<answer>{ex['answer']}</answer>"), ex) for _, ex in exs]
                    for _, _, ds, exs in levels]
            means = " ".join(f"{sum(g) / len(g):.2f}" for g in gold)
            flag = "" if all(min(g) == 1.0 for g in gold) else "  <-- GOLD != 1"
            print(f"[dry-run] {task:<28} L={len(levels):2d} build={time.time() - t0:5.1f}s gold/level: {means}{flag}")
            print(f"=== prompt: {task} L{levels[0][0]} ===\n{render(levels[0][3][0][1]['question'])}\n=== end ===")
        return

    import torch
    from vllm import LLM, SamplingParams

    # 1) Data + prompts for this shard.
    items, prompts = [], []  # items: (task, level, cfg, ds, idx, example)
    for task in all_shards[args.shard]:
        for lvl, cfg, ds, exs in build(task, args.n, args.seed):
            for i, ex in exs:
                items.append((task, lvl, cfg, ds, i, ex))
                prompts.append(render(ex["question"]))
    print(f"[shard {args.shard}] tasks={all_shards[args.shard]} prompts={len(prompts)}")

    # 2) Generate.
    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
                 max_model_len=args.max_model_len, tensor_parallel_size=max(1, torch.cuda.device_count()),
                 disable_log_stats=True, enable_prefix_caching=True, seed=args.seed)
    sp = SamplingParams(n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.time()
    outs = engine.generate(prompts, sp)
    print(f"[gen] {len(prompts)} prompts x n={args.n_samples} in {time.time() - t0:.1f}s")

    # 3) Score + save.
    out_dir = Path(args.out_dir) / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"shard_{args.shard:02d}.jsonl"
    with open(path, "w") as f:
        for (task, lvl, cfg, ds, i, ex), req in zip(items, outs):
            comps = [o.text for o in req.outputs]
            parsed = [extract_answer(c) for c in comps]
            oks = []
            for a in parsed:
                try:
                    oks.append(ds.score_answer(a, ex) == 1.0)
                except Exception:
                    oks.append(False)
            f.write(json.dumps({"task": task, "level": lvl, "cfg": cfg, "idx": i, "question": ex["question"],
                                "gold": ex["answer"], "completions": comps, "parsed": parsed, "oks": oks,
                                "finish_reasons": [o.finish_reason for o in req.outputs],
                                "pass1": sum(oks) / len(oks), "pass8": float(any(oks))}, default=str) + "\n")
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
