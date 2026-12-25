"""Sorting L128, 300 steps, mini-batch 32: SGS (REINFORCE½) learnability / percentile vs. SSP + REINFORCE½, v1.

    main_mbs32_300steps.{pdf,png}   val pass@1 (all lengths) vs. step 0..300, Base dotted
    main_mbs32_300steps.csv         periodic val scores
Reads <dir>/{periodic,final} written by eval_rsolve_mv_qwen3_4b_150steps.sbatch.

Usage:
    python -m visualize.sorting_main_mbs32_300steps \
        --results-dir files/results/sgs/sorting_main_mbs32_qwen3-4b_300steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import final_scores, key, periodic_scores
from visualize.sorting_main_mbs32 import save

STEPS = range(0, 301, 10)
# run dir -> (legend name, color)
SERIES = {
    "sgs-reinforce-half-learnability-nocut-conjv1-mbs32-L128": ("SGS (REINFORCE½, learnability)", _TAB10[0]),
    "sgs-reinforce-half-conjv1-mbs32-L128": ("SGS (REINFORCE½, percentile)", _TAB10[4]),
    "sgs-calib-len-reinforce-half-n1000-t1-conjv1-mbs32-L128": ("Simplified Self Play + REINFORCE½", _TAB10[6]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    r, task = args.results_dir, TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    rows = []
    for label in SERIES:
        run = r / label
        if not (run / "final").is_dir():
            print(f"Skipping {run}: no final eval")
            continue
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, **row}
                 for row in periodic_scores(run / "periodic", "sgs", task, train, task, val, steps=STEPS)]
    df = pd.DataFrame(rows)
    df = df[(df["split"] == "val") & (df["length"] == "all")]
    df.to_csv(r / "main_mbs32_300steps.csv", index=False)
    base = pd.DataFrame(final_scores(r / "base" / "final", val))

    df = df[df["k"] == 1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(base[(base["k"] == 1) & (base["length"] == "all")]["pass"].item(), ls=":", color="gray",
               label="Base")
    for label, (name, color) in SERIES.items():
        d = df[df["label"] == label].sort_values("step")
        ax.plot(d["step"], d["pass"], marker="o", markersize=2, lw=2, color=color, label=name)
    ax.set(xlabel="Solver step", ylabel="Val pass@1 (all lengths)", xticks=STEPS[::5],
           title="Sorting L128, Qwen3-4B, mini-batch 32, v1 prompt")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, r / "main_mbs32_300steps")
    print(f"[plot] wrote {r}/main_mbs32_300steps.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
