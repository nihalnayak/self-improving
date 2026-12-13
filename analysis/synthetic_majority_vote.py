"""Majority-vote label accuracy on synthetic problems from the 150-step SGS pre-filter gold runs.

For each task's gold-verifier / percentile run, samples base --model 8x on every distinct
iteration-1 synthetic problem (sgs.eval_sort prompt + sampling) and applies the training MV rule
(sgs.sgs_onpolicy_grpo_majority_vote.majority_vote) with no threshold, 0.5, 0.75 and the 4/8–6/8 band
(label only if 4-6 of 8 votes agree). Each iteration-1 synthetic.jsonl row is then no label
(below threshold / outside band), correct (label passes task.verify) or incorrect. Iteration 1 only: later iterations' Solver is no longer the base model.

Outputs (under --out-dir):
    mv_accuracy.pdf / .png     stacked bars per task: correct / incorrect / no label
    mv_accuracy.csv            per-(task, threshold) counts and fractions
    mv_samples_<task>.jsonl    eval_sort rows per distinct problem
    (--band-only: only the band, written as mv_accuracy_band.*)

Usage:
    python -m analysis.synthetic_majority_vote [--model Qwen/Qwen3-4B] [--band-only]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM  # noqa: E402

from analysis.synthetic_difficulty import key  # noqa: E402
from sgs import eval_sort  # noqa: E402
from sgs.sgs_onpolicy_grpo_majority_vote import majority_vote  # noqa: E402
from sgs.tasks import TASKS  # noqa: E402

# task -> (train config, slurm job id of the 150-step gold-verifier percentile pre-filter run)
RUNS = {"sorting": ("L128", "65323239"),
        "lcm_wo_coprime": ("L32", "114906"),
        "preorder": ("L128", "115086")}
THRESHOLDS = {"MV": (0.0, 1.0), "MV ≥ 0.5": (0.5, 1.0), "MV ≥ 0.75": (0.75, 1.0),
              "MV 4/8–6/8": (0.5, 0.75)}   # label -> (min, max) majority agreement
K = 8
OUTCOMES = {"correct": "tab:green", "incorrect": "tab:red", "below": "tab:gray"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", type=Path, default=Path("/n/netscratch/dam_lab/Lab/nnayak1/sgs/runs"))
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/sgs/synthetic_majority_vote"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="base Solver for the k samples")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--band-only", action="store_true", help="only the 4/8–6/8 MV band")
    args = ap.parse_args()
    thresholds = {"MV 4/8–6/8": THRESHOLDS["MV 4/8–6/8"]} if args.band_only else THRESHOLDS
    stem = "mv_accuracy_band" if args.band_only else "mv_accuracy"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = None
    stats = []
    for task_name, (config, job) in RUNS.items():
        task = TASKS[task_name]
        (run,) = args.runs_root.glob(f"*/*-j{job}")
        with open(run / "synthetic.jsonl") as f:   # json, not load_dataset: lcm ints overflow float64
            problems = [r["synthetic"] for r in map(json.loads, f) if r["iter"] == 1]
        uniq = list({key(p): p for p in problems}.values())
        print(f"[load] {task_name}: {len(problems)} iter-1 rows, {len(uniq)} distinct from {run.name}")

        ev = eval_sort.parse_args(["--checkpoints", args.model, "--task", task_name, "--n", str(K),
                                   "--gpu-memory-utilization", str(args.gpu_memory_utilization)])
        if llm is None:
            llm = LLM(model=args.model, dtype="bfloat16", max_model_len=ev.max_model_len,
                      gpu_memory_utilization=ev.gpu_memory_utilization,
                      enable_prefix_caching=True, disable_log_stats=True, seed=ev.seed)
        m, rows = eval_sort.evaluate(llm, tok, uniq, ev)
        print(f"[eval] {task_name}: pass@{K}={m[f'pass@{K}/all']:.3f}")
        with open(args.out_dir / f"mv_samples_{task_name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

        texts = [t for r in rows for t in r["completions"]]
        for label, (lo, hi) in thresholds.items():
            _, agree, picks = majority_vote(texts, K, lo, task)
            picks = [i if a <= hi else None for i, a in zip(picks, agree)]
            outcome = {key(p): "below" if i is None else
                       "correct" if task.verify(texts[i], p) else "incorrect"
                       for p, i in zip(uniq, picks)}
            counts = pd.Series([outcome[key(p)] for p in problems]).value_counts()
            stats.append({"task": task_name, "config": config, "threshold": label, "n": len(problems),
                          **{f"n_{o}": int(counts.get(o, 0)) for o in OUTCOMES},
                          **{f"frac_{o}": counts.get(o, 0) / len(problems) for o in OUTCOMES}})
            print(f"[mv] {task_name} {label}: " + ", ".join(f"{o}={stats[-1][f'frac_{o}']:.3f}" for o in OUTCOMES))
    df = pd.DataFrame(stats)
    df.to_csv(args.out_dir / f"{stem}.csv", index=False)

    fig, axes = plt.subplots(1, len(RUNS), figsize=(5 * len(RUNS), 4), sharey=True)
    for ax, (task_name, (config, _)) in zip(axes, RUNS.items()):
        d = df[df["task"] == task_name]
        bottom = 0
        for o, color in OUTCOMES.items():
            ax.bar(d["threshold"], d[f"frac_{o}"], bottom=bottom, color=color,
                   label="no label" if o == "below" else o)
            bottom = bottom + d[f"frac_{o}"].to_numpy()
        ax.set_title(f"{task_name} (train {config.removeprefix('L')})")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(f"Fraction of iter-1 synthetic problems ({args.model.split('/')[-1]}, k={K})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=len(OUTCOMES), frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
