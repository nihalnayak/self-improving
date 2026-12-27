"""Avg pass@1 vs curriculum level on all Reasoning Gym tasks (misc.rg_all_benchmark shards).

One figure, 15 subplots (3x5), 7 tasks per subplot (alphabetical), one line per task,
error bars = 95% CI over problems. Writes <out-dir>/summary.{png,pdf}.

Usage:
    python -m visualize.rg_all --data /n/netscratch/dam_lab/Lab/nnayak1/rg_all/Qwen_Qwen3-4B \
        --out-dir files/results/rg_all/Qwen3-4B
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="dir with shard_XX.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--title", default="avg pass@1 over 8 samples")
    ap.add_argument("--panels", type=int, default=15)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(args.data.glob("shard_*.jsonl")):
        with open(path) as f:
            rows += [{"task": r["task"], "level": r["level"], "pass@1": 100 * r["pass1"]} for r in map(json.loads, f)]
    df = pd.DataFrame(rows)

    tasks = sorted(df.task.unique())
    per = -(-len(tasks) // args.panels)
    ncols = 5
    nrows = -(-args.panels // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for k, ax in enumerate(axes.flat):
        group = tasks[k * per:(k + 1) * per]
        if not group:
            ax.axis("off")
            continue
        d = df[df.task.isin(group)]
        sns.lineplot(data=d, x="level", y="pass@1", hue="task", hue_order=group, marker="o",
                     errorbar=("ci", 95), ax=ax, palette="tab10")
        ax.set(title=f"{group[0]} … {group[-1]}", xlabel="curriculum level", ylabel="pass@1 (%)", ylim=(-3, 103))
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(args.title)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"summary.{ext}", dpi=150)
    print(f"[saved] {args.out_dir}/summary.png/.pdf")


if __name__ == "__main__":
    main()
