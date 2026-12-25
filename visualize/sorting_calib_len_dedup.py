"""Sorting L128, v1 prompt: deduplicated synthetic problems (--dedup) vs. SGS (REINFORCE½) and SSP baselines.

Two panels (150 and 300 Solver steps), val pass@1 (all lengths) vs. step, Base dotted. Solid = no dedup,
dashed = --dedup. SGS (REINFORCE½) learnability / percentile and SSP epoch (REINFORCE½, 1000 per round) from the
mbs32 dirs; SSP eager (GRPO, 320 per round) from the mbs32 dirs, and its 150-step no-dedup run from --eager-150.
GRPO½ (--solve-rate-max 0.5): SGS (GRPO½, percentile) at 150 steps (red) and SSP eager GRPO½ (green dash-dot).
    calib_len_dedup.{pdf,png,csv}   written to --dir-300
Reads <dir>/{periodic,final} written by eval_rsolve_mv_qwen3_4b_150steps.sbatch; runs without final are skipped.

Usage:
    python -m visualize.sorting_calib_len_dedup \
        --dir-150 files/results/sgs/sorting_main_mbs32_qwen3-4b_150steps_seed0 \
        --dir-300 files/results/sgs/sorting_main_mbs32_qwen3-4b_300steps_seed0 \
        --eager-150 files/results/sgs/sorting_rsolve_mv_qwen3-4b_150steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import final_scores, key, periodic_scores
from visualize.sorting_main_mbs32 import save

# label -> (run subdir, "main" = --dir-{150,300} / "eager" = --eager-150, legend name, color, linestyle)
SERIES = {
    "sgs-learn": ("sgs-reinforce-half-learnability-nocut-conjv1-mbs32-L128", "main",
                  "SGS (REINFORCE½, learnability)", _TAB10[0], "-"),
    "sgs-pct": ("sgs-reinforce-half-conjv1-mbs32-L128", "main", "SGS (REINFORCE½, percentile)", _TAB10[4], "-"),
    "ssp-epoch": ("sgs-calib-len-reinforce-half-n1000-t1-conjv1-mbs32-L128", "main",
                  "SSP epoch (REINFORCE½, 1000/round)", _TAB10[6], "-"),
    "ssp-epoch-dedup": ("sgs-calib-len-reinforce-half-n1000-t1-dedup-conjv1-mbs32-L128", "main",
                        "SSP epoch (REINFORCE½, 1000/round), dedup", _TAB10[6], "--"),
    "ssp-eager": ("sgs-calib-len-n320-t1-conjv1-L128", "eager", "SSP eager (GRPO, 320/round)", _TAB10[2], "-"),
    "ssp-eager-dedup": ("sgs-calib-len-n320-t1-dedup-conjv1-L128", "main",
                        "SSP eager (GRPO, 320/round), dedup", _TAB10[2], "--"),
    "sgs-grpo-half-pct": ("sgs-grpo-half-conjmatch-v1-L128", "main", "SGS (GRPO½, percentile)", _TAB10[3], "-"),
    "ssp-eager-grpo-half": ("sgs-calib-len-n320-t1-grpo-half-conjv1-L128", "main",
                            "SSP eager (GRPO½, 320/round)", _TAB10[2], "-."),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir-150", type=Path, required=True)
    ap.add_argument("--dir-300", type=Path, required=True)
    ap.add_argument("--eager-150", type=Path, required=True, help="results dir of the 150-step eager v1 run")
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    panels = {150: args.dir_150, 300: args.dir_300}
    rows = []
    for steps, main_dir in panels.items():
        for label, (sub, where, *_) in SERIES.items():
            run = (args.eager_150 if where == "eager" and steps == 150 else main_dir) / sub
            if not (run / "final").is_dir():
                print(f"Skipping {run}: no final eval")
                continue
            train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
            rows += [{"panel": steps, "label": label, **row}
                     for row in periodic_scores(run / "periodic", "sgs", task, train, task, val,
                                                steps=range(0, steps + 1, 10))]
    df = pd.DataFrame(rows)
    df = df[(df["split"] == "val") & (df["length"] == "all")]
    df.to_csv(args.dir_300 / "calib_len_dedup.csv", index=False)

    df = df[df["k"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (steps, main_dir) in zip(axes, panels.items()):
        base = pd.DataFrame(final_scores(main_dir / "base" / "final", val))
        ax.axhline(base[(base["k"] == 1) & (base["length"] == "all")]["pass"].item(), ls=":", color="gray",
                   label="Base")
        for label, (_, _, name, color, ls) in SERIES.items():
            d = df[(df["panel"] == steps) & (df["label"] == label)].sort_values("step")
            if len(d):
                ax.plot(d["step"], d["pass"], marker="o", markersize=2, lw=2, ls=ls, color=color, label=name)
        ax.set(title=f"{steps} Solver steps", xlabel="Solver step", xticks=range(0, steps + 1, 50))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Val pass@1 (all lengths)")
    handles = {h.get_label(): h for ax in axes for h in ax.get_lines()}
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.suptitle("Sorting L128, Qwen3-4B, v1 prompt: deduplicated synthetic problems (dashed)")
    fig.tight_layout()
    save(fig, args.dir_300 / "calib_len_dedup")
    print(f"[plot] wrote {args.dir_300}/calib_len_dedup.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
