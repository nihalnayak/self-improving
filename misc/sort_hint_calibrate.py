"""Compare Qwen3 models on sorting with K revealed values.

Each solver gets the same `--n-lists` random lists of `--length` ints in
[lo, hi] (or a seeded sample of `--dataset`). Each hint reveals K values of the
sorted list, for every K in `--ks` (K=0: no hint), worded by `--hint-style`:
    smallest  the first K values, "The K smallest numbers ..." (default)
    prefix    the first K values, hinted-SGS Solver wording (sgs_hinted.train.render_hint)
    masked    K values at random positions, the rest X, hinted-SGS wording;
              `--n-masks` random masks per (list, K), pooled in the summary
Each (list, K) is sampled `--n-samples` times at each of `--temperatures`;
we report per (temperature, K):
    pass@5  fraction of lists with >=1 exact-correct sample
    pass@1  mean per-sample accuracy

Usage:
    python -m misc.sort_hint_calibrate
    python -m misc.sort_hint_calibrate --model Qwen/Qwen3-4B
    python -m misc.sort_hint_calibrate --model Qwen/Qwen3-4B --dataset data/sorting/sorting_1000_L64.jsonl \
        --hint-style masked --n-masks 5 --ks $(seq 0 63)
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from misc.sort_benchmark import PROMPT_TEMPLATE, parse_sorted


DEFAULT_MODELS = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B")


def chat(tok, content, thinking):
    return tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
    )


def render_hint(gold, k):
    """First k values of gold; empty string for k=0 (no hint)."""
    if not k:
        return ""
    L = len(gold)
    return (f"The {k} smallest numbers, in ascending order, are: "
            f"{', '.join(map(str, gold[:k]))}.\n"
            f"They are only the first {k} of the {L} numbers. Your answer must "
            f"contain all {L} numbers: these {k}, followed by the remaining "
            f"{L - k} numbers in ascending order, in a single \\boxed{{[...]}}.")


def sgs_hint(gold, k, revealed, style):
    """hinted-SGS Solver hint text (after "Hint: "); empty string for k=0 (no hint)."""
    if not k:
        return ""
    from sgs_hinted.train import render_hint as sgs_render   # imports verl: only for these styles
    hint = gold[:k] if style == "prefix" else [g if i in revealed else None for i, g in enumerate(gold)]
    return sgs_render(hint, style).removeprefix("\n\nHint: ")


def solver_text(xs, hint):
    text = PROMPT_TEMPLATE.format(list_str=str(xs))
    return text + f"\n\nHint: {hint}" if hint else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    help="Run only this checkpoint (default: compare Qwen3-1.7B, 4B, and 8B)")
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--dataset", help="jsonl with a `list` per row: sample --n-lists lists from it "
                                      "(--length is then the data's)")
    ap.add_argument("--hint-style", choices=["smallest", "prefix", "masked"], default="smallest")
    ap.add_argument("--n-masks", type=int, default=1, help="masked: random masks per (list, K)")
    ap.add_argument("--n-lists", type=int, default=10)
    ap.add_argument("--ks", type=int, nargs="+", default=list(range(0, 128, 8)))
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=10000)
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--temperatures", type=float, nargs="+",
                    default=[0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--thinking", action="store_true", help="solver thinking")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--out-dir", default="files/results/sorting_hints_sweep")
    args = ap.parse_args()

    if args.model is not None:
        run_model(args)
        return

    comparison = []
    for model in DEFAULT_MODELS:
        print(f"\n=== Running {model} ===", flush=True)
        # Process exit releases vLLM's GPU memory before the next model starts.
        subprocess.run([sys.executable, "-m", "misc.sort_hint_calibrate",
                        "--model", model, *sys.argv[1:]], check=True)
        summary_path = model_out_dir(args.out_dir, model) / "summary.json"
        summary = json.loads(summary_path.read_text())["summary"]
        comparison.extend({"model": model, "k": row["k"],
                           "temperature": row["temperature"], "pass@1": row["pass@1"]}
                          for row in summary)

    comparison_path = Path(args.out_dir) / "pass_at_1.csv"
    pd.DataFrame(comparison).to_csv(comparison_path, index=False)
    print(f"\n[saved] {comparison_path}")


def model_out_dir(out_dir, model):
    return Path(out_dir) / model.split("/")[-1]


def run_model(args):
    out_dir = model_out_dir(args.out_dir, args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    if args.dataset:
        with open(args.dataset) as f:
            lists = rng.sample([json.loads(line)["list"] for line in f], args.n_lists)
        args.length = len(lists[0])
    else:
        lists = [[rng.randint(args.lo, args.hi) for _ in range(args.length)]
                 for _ in range(args.n_lists)]
    golds = [sorted(xs) for xs in lists]
    n = args.n_samples
    n_masks = args.n_masks if args.hint_style == "masked" else 1

    tok = AutoTokenizer.from_pretrained(args.model)
    base = []
    for i in range(args.n_lists):
        for k in args.ks:
            for mask_id in range(n_masks):
                revealed = (sorted(rng.sample(range(args.length), k)) if args.hint_style == "masked"
                            else list(range(k)))
                hint = (render_hint(golds[i], k) if args.hint_style == "smallest"
                        else sgs_hint(golds[i], k, set(revealed), args.hint_style))
                base.append({"list_id": i, "input": lists[i], "k": k, "mask_id": mask_id,
                             "revealed": revealed, "hint": hint})
    prompts = [chat(tok, solver_text(r["input"], r["hint"]), args.thinking)
               for r in base]
    print(f"=== example prompt (list 0, K={args.ks[1] if len(args.ks) > 1 else args.ks[0]}) ===")
    print(prompts[min(1, len(prompts) - 1)])

    engine = LLM(
        model=args.model, dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        disable_log_stats=True, enable_prefix_caching=True,
    )
    rows = []
    for temp in args.temperatures:
        sp = SamplingParams(n=n, temperature=temp,
                            max_tokens=args.max_tokens, seed=args.seed)
        outs = engine.generate(prompts, sp)
        for r, out in zip(base, outs):
            gold = golds[r["list_id"]]
            preds = [parse_sorted(o.text) for o in out.outputs]
            rows.append({**r, "temperature": temp,
                         "outputs": [o.text for o in out.outputs],
                         "correct": [p == gold for p in preds],
                         "pred_len": [None if p is None else len(p) for p in preds]})

    with open(out_dir / "samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary = []
    for temp in args.temperatures:
        for k in args.ks:
            cs = [r["correct"] for r in rows if r["k"] == k and r["temperature"] == temp]
            summary.append({"temperature": temp, "k": k,
                            "pass@5": sum(any(c) for c in cs) / len(cs),
                            "pass@1": sum(map(sum, cs)) / (len(cs) * n)})

    df = pd.DataFrame(summary)
    for metric in ("pass@5", "pass@1"):
        print(f"\n=== {metric} (rows K, cols temperature) ===")
        print(df.pivot(index="k", columns="temperature", values=metric).round(2).to_string())

    (out_dir / "summary.json").write_text(json.dumps(
        {"args": vars(args), "summary": summary}, indent=2))

    sns.set_theme(style="whitegrid")
    long = df.melt(["temperature", "k"], var_name="metric", value_name="accuracy")
    g = sns.relplot(long, x="k", y="accuracy", hue="temperature", col="metric",
                    kind="line", marker="o", palette="viridis", height=4, aspect=1.3)
    g.set(xlabel="K (sorted values revealed)", ylim=(-0.02, 1.02))
    if len(args.ks) <= 32:
        g.set(xticks=args.ks)
    g.figure.suptitle(f"{args.model.split('/')[-1]}: sort L={args.length}, "
                      f"{args.n_lists} lists x {n} samples", y=1.03)
    g.savefig(out_dir / "pass_at_k.png", dpi=150)
    plt.close("all")

    for temp in args.temperatures:
        grid = pd.DataFrame([{"list": r["list_id"], "k": r["k"], "solves": sum(r["correct"])}
                             for r in rows if r["temperature"] == temp]
                            ).pivot_table(index="list", columns="k", values="solves", aggfunc="sum")
        annot = len(args.ks) <= 32
        plt.figure(figsize=(1 + (0.5 if annot else 0.12) * len(args.ks), 1 + 0.4 * args.n_lists))
        ax = sns.heatmap(grid, annot=annot, fmt="d", cmap="viridis", vmin=0, vmax=n * n_masks,
                         cbar_kws={"label": f"correct / {n * n_masks}"})
        ax.set(xlabel="K (sorted values revealed)", ylabel="list",
               title=f"{args.model.split('/')[-1]}: correct samples per list and K, T={temp}")
        plt.tight_layout()
        plt.savefig(out_dir / f"heatmap_T{temp}.png", dpi=150)
        plt.close()
    print(f"\n[saved] {out_dir}/summary.json, samples.jsonl, pass_at_k.png, heatmap_T*.png")


if __name__ == "__main__":
    main()
