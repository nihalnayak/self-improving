"""Sorting L128, 300 steps, mini-batch 32: SGS (REINFORCE½) learnability / percentile vs. SSP + REINFORCE½, v1.

    main_mbs32_300steps.{pdf,png}   val pass@1 (all lengths) vs. step 0..300, Base dotted
    main_mbs32_300steps_final_by_length_pass{1,5,8}.{pdf,png}  final val pass@k (step 300) vs. list length
    main_mbs32_300steps.csv         periodic val scores (all lengths), and final val pass@1/5/8 by length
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
from visualize.sort_steps_match_150 import LEVELS, final_scores, key, periodic_scores
from visualize.sorting_main_mbs32 import KS, save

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
    rows, final = [], []
    for label in SERIES:
        run = r / label
        if not (run / "final").is_dir():
            print(f"Skipping {run}: no final eval")
            continue
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, **row}
                 for row in periodic_scores(run / "periodic", "sgs", task, train, task, val, steps=STEPS)]
        final += [{"label": label, "kind": "final", "step": STEPS[-1], "split": "val", **row}
                  for row in final_scores(run / "final", val)]
    df = pd.DataFrame(rows)
    df = df[(df["split"] == "val") & (df["length"] == "all")].assign(kind="periodic")
    final = pd.DataFrame(final)
    final = final[final["length"] != "all"]
    pd.concat([df, final]).to_csv(r / "main_mbs32_300steps.csv", index=False)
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

    for k in KS:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        b = base[(base["k"] == k) & (base["length"] != "all")]
        ax.plot(b["length"].astype(int), b["pass"], ls=":", marker="o", markersize=3, color="gray", label="Base")
        for label, (name, color) in SERIES.items():
            d = final[(final["label"] == label) & (final["k"] == k)]
            ax.plot(d["length"].astype(int), d["pass"], marker="o", markersize=3, lw=2, color=color, label=name)
        ax.set(xlabel="Validation list length", ylabel=f"Val pass@{k} at step {STEPS[-1]}",
               xticks=LEVELS["sorting"], ylim=(0, 1), title="Sorting L128, mini-batch 32, v1 prompt")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(alpha=0.25)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout()
        save(fig, r / f"main_mbs32_300steps_final_by_length_pass{k}")
    print(f"[plot] wrote {r}/main_mbs32_300steps{{,_final_by_length_pass1,5,8}}.{{pdf,png}} and .csv")


if __name__ == "__main__":
    main()
