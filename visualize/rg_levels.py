"""Avg pass@1 vs anchor level on the 5 Reasoning Gym tasks (misc.rg_levels_benchmark output).

Reads <items> (one row per problem: task, level, oks, finish_reasons, pass1) and writes to <out-dir>:
    summary.png / .pdf   one subplot per task, x = Table 4 level, y = avg pass@1 (%),
                         error bars = 95% CI over problems
    summary.csv          task, level, pass@1 (%), truncated (% of samples hitting max_tokens)

Usage:
    python -m visualize.rg_levels
    python -m visualize.rg_levels --items /n/netscratch/dam_lab/Lab/nnayak1/rg_levels/<model>/items.jsonl
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

TASKS = ["countdown", "sokoban", "dice", "decimal_arithmetic", "largest_island"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path,
                    default=Path("/n/netscratch/dam_lab/Lab/nnayak1/rg_levels/Qwen_Qwen3-4B/items.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/rg_levels"))
    ap.add_argument("--title", default="Qwen3-4B (no thinking), avg pass@1 over 8 samples")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.items) as f:
        df = pd.DataFrame([{"task": r["task"], "level": r["level"], "pass@1": 100 * r["pass1"],
                            "truncated": 100 * sum(x == "length" for x in r["finish_reasons"])
                            / len(r["finish_reasons"])} for r in map(json.loads, f)])

    summ = df.groupby(["task", "level"]).mean().round(1).reset_index()
    print(summ.to_string(index=False))
    summ.to_csv(args.out_dir / "summary.csv", index=False)

    tasks = [t for t in TASKS if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.5), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        d = df[df.task == task]
        sns.lineplot(data=d, x="level", y="pass@1", marker="o", errorbar=("ci", 95), ax=ax)
        ax.set_xticks(sorted(d.level.unique()))
        ax.set(title=task, xlabel="level (paper Table 4)", ylabel="pass@1 (%)", ylim=(-3, 103))
    fig.suptitle(args.title)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"summary.{ext}", dpi=150)
    print(f"[saved] {args.out_dir}/summary.png/.pdf and summary.csv")


if __name__ == "__main__":
    main()
