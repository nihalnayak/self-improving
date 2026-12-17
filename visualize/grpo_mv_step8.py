"""Sorting step8, 50 steps: gold-label GRPO (k=8) vs. majority-vote-only GRPO (k=32; MV, MV >= 0.5, MV >= 0.75).

Left: periodic val pass@8 (all lengths) every 10 steps. Right: final val pass@8 by list length at step 50.
Reads <results-dir>/<label>/{periodic,final} written by eval_sorting_qwen3_4b_150steps.sbatch.

Outputs (under --results-dir): grpo_mv_step8.{pdf,png,csv}

Usage:
    python -m visualize.grpo_mv_step8 --results-dir files/results/sgs/sorting_grpo_mv_k32_qwen3-4b_50steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import final_scores, key, periodic_scores

SERIES = {"grpo-gold-k8-step8-50steps": ("GRPO gold (k=8)", _TAB10[0]),
          "grpo-mv0-k32-step8-50steps": ("GRPO MV (k=32)", _TAB10[1]),
          "grpo-mv0.5-k32-step8-50steps": ("GRPO MV ≥ 0.5 (k=32)", _TAB10[2]),
          "grpo-mv0.75-k32-step8-50steps": ("GRPO MV ≥ 0.75 (k=32)", _TAB10[3])}
STEPS = tuple(range(0, 51, 10))
K = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    rows = []
    for label in SERIES:
        run = args.results_dir / label
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, "kind": "periodic", **r}
                 for r in periodic_scores(run / "periodic", "grpo", task, train, task, val, steps=STEPS)]
        rows += [{"label": label, "kind": "final", "step": STEPS[-1], "split": "val", **r}
                 for r in final_scores(run / "final", val)]
    df = pd.DataFrame(rows)
    df.to_csv(args.results_dir / "grpo_mv_step8.csv", index=False)

    df = df[(df["split"] == "val") & (df["k"] == K)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, (name, color) in SERIES.items():
        d = df[(df["label"] == label) & (df["kind"] == "periodic") & (df["length"] == "all")].sort_values("step")
        left.plot(d["step"], d["pass"], marker="o", markersize=4, lw=2, color=color, label=name)
        d = df[(df["label"] == label) & (df["kind"] == "final") & (df["length"] != "all")]
        d = d.assign(length=d["length"].astype(int)).sort_values("length")
        right.plot(d["length"], d["pass"], marker="o", markersize=4, lw=2, color=color, label=name)
    left.set(xlabel="Solver step", ylabel=f"Val pass@{K} (all lengths)", xticks=STEPS, ylim=(0, 1))
    right.set(xlabel="List length", ylabel=f"Val pass@{K} at step {STEPS[-1]}", ylim=(0, 1))
    for ax in (left, right):
        ax.grid(alpha=0.25)
    left.legend(frameon=False)
    fig.suptitle("Sorting step8, Qwen3-4B: gold vs. majority-vote GRPO rewards")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.results_dir / f"grpo_mv_step8.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.results_dir}/grpo_mv_step8.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
