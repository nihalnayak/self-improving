"""Sorting L128 / L64, 50 steps: GRPO with prefix-reward hints (K step 4 / 8 / 16) vs. plain and prompt-hint GRPO.

One figure per train set. Left: periodic val pass@1 (all lengths) every 10 steps. Right: val pass@1 by list
length at step 50 (periodic eval, so every series is scored the same way). pass@1, not pass@8: the 150-step
sweep's periodic evals (plain and prompt-hint GRPO L128, steps 0-50 reused here) drew one val sample per list.
Base is the dotted line (final eval of Qwen3-4B, 8 samples).

Reads <results-dir>/<label>/periodic (eval_sorting_qwen3_4b_150steps.sbatch) and, for L128, the plain and
prompt-hint runs of --sweep-dir. Outputs (under --results-dir): grpo_prefix_{L128,L64}.{pdf,png}, grpo_prefix.csv
(also holds the new runs' final val pass@1/5/8 at step 50).

Usage:
    python -m visualize.grpo_prefix --results-dir files/results/sgs/sorting_grpo_prefix_qwen3-4b_50steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import final_scores, key, periodic_scores

STEPS = tuple(range(0, 51, 10))
K = 1
PREFIX = {f"grpo-prefix-step{s}-{{config}}-50steps": (f"GRPO + prefix reward (K step {s})", _TAB10[c])
          for s, c in ((4, 3), (8, 1), (16, 4))}
# (results dir: "new" = --results-dir, "sweep" = --sweep-dir; label pattern) -> (legend name, color)
SERIES = {
    "L128": {("sweep", "grpo-L128"): ("GRPO", "black"),
             ("sweep", "grpo-L128-hint-step4"): ("GRPO + prompt hints (K step 4)", _TAB10[0]),
             ("sweep", "grpo-L128-hint-step8"): ("GRPO + prompt hints (K step 8)", _TAB10[2]),
             **{("new", p.format(config="L128")): v for p, v in PREFIX.items()}},
    "L64": {("new", "grpo-gold-L64-50steps"): ("GRPO", "black"),
            **{("new", p.format(config="L64")): v for p, v in PREFIX.items()}},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--sweep-dir", type=Path,
                    default=Path("files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0"))
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    sorting = TASKS["sorting"]
    val = {key(p): (p, sorting.level(p)) for p in sorting.load(str(args.validation))}
    dirs = {"new": args.results_dir, "sweep": args.sweep_dir}
    rows = [{"config": "base", "label": "base", "kind": "final", "split": "val", **r}
            for r in final_scores(args.sweep_dir / "base" / "final", val)]
    for config, series in SERIES.items():
        for where, label in series:
            run = dirs[where] / label
            run_args = json.loads((run / "periodic" / "args.json").read_text())
            task = TASKS[run_args.get("task", "sorting")]
            train = task.load(run_args["dataset"])
            rows += [{"config": config, "label": label, "kind": "periodic", **r}
                     for r in periodic_scores(run / "periodic", "grpo", task, train, sorting, val, steps=STEPS)]
            if where == "new":
                rows += [{"config": config, "label": label, "kind": "final", "step": STEPS[-1], "split": "val", **r}
                         for r in final_scores(run / "final", val)]
    df = pd.DataFrame(rows)
    df.to_csv(args.results_dir / "grpo_prefix.csv", index=False)

    df = df[(df["split"] == "val") & (df["k"] == K)]
    base = df[df["label"] == "base"]
    base_all = base.loc[base["length"] == "all", "pass"].item()
    base_len = base[base["length"] != "all"].assign(length=lambda d: d["length"].astype(int)).sort_values("length")
    for config, series in SERIES.items():
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
        left.axhline(base_all, ls=":", color="gray", label="Base")
        right.plot(base_len["length"], base_len["pass"], ls=":", color="gray", label="Base")
        d = df[(df["config"] == config) & (df["kind"] == "periodic")]
        for (_, label), (name, color) in series.items():
            r = d[(d["label"] == label) & (d["length"] == "all")].sort_values("step")
            left.plot(r["step"], r["pass"], marker="o", markersize=4, lw=2, color=color, label=name)
            r = d[(d["label"] == label) & (d["step"] == STEPS[-1]) & (d["length"] != "all")]
            r = r.assign(length=r["length"].astype(int)).sort_values("length")
            right.plot(r["length"], r["pass"], marker="o", markersize=4, lw=2, color=color, label=name)
        left.set(xlabel="Solver step", ylabel=f"Val pass@{K} (all lengths)", xticks=STEPS, ylim=(0, 1))
        right.set(xlabel="List length", ylabel=f"Val pass@{K} at step {STEPS[-1]}", ylim=(0, 1))
        for ax in (left, right):
            ax.grid(alpha=0.25)
        left.legend(frameon=False, fontsize=8)
        fig.suptitle(f"Sorting {config}, Qwen3-4B: prefix-reward hints vs. GRPO (50 steps)")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(args.results_dir / f"grpo_prefix_{config}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"[plot] wrote {args.results_dir}/grpo_prefix_{{L128,L64}}.{{pdf,png}} and grpo_prefix.csv")


if __name__ == "__main__":
    main()
