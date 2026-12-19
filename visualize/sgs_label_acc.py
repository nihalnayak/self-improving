"""Sorting L128, 150 steps: SGS with simulated label accuracy p on synthetic problems (p = 0.5 .. 0.9; 1 = gold).

Per synthetic problem, the label is gold with probability p, else the most common wrong rollout answer (no vote);
it sets both the Solver reward and s(x~) for R_solve (percentile). MV >= 0.5 / 0.75 runs (dashed) for reference.
Base (dotted) is the final eval of Qwen3-4B.
    sgs_label_acc.{pdf,png}                      val pass@1 / pass@5 / pass@8 (all lengths) vs. step 10..150
    sgs_label_acc_by_length_pass{1,5,8}.{pdf,png}  one subplot per val list length (8..128), pass@k vs. step
    sgs_label_acc.csv                            periodic scores, and final val pass@1/5/8 at step 150
Reads <results-dir>/<label>/{periodic,final} written by eval_rsolve_mv_qwen3_4b_150steps.sbatch.

Usage:
    python -m visualize.sgs_label_acc --results-dir files/results/sgs/sorting_rsolve_mv_qwen3-4b_150steps_seed0 \
        --gold-percentile-dir files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0/sgs-onpolicy-grpo-prefilter-L128
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import seaborn as sns

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import LEVELS, STEPS, final_scores, key, periodic_scores

ACCS = ("0.5", "0.6", "0.7", "0.8", "0.9")
GOLD = "gold"
SERIES = {**{f"sgs-onpolicy-grpo-prefilter-labelacc{a}-percentile-L128": (f"Label correct p = {a}", color, "-")
             for a, color in zip(ACCS, sns.color_palette("viridis", len(ACCS)))},
          GOLD: ("Gold (p = 1)", "black", "-"),
          "sgs-onpolicy-grpo-prefilter-mv0.5-percentile-L128": ("MV ≥ 0.5", _TAB10[0], "--"),
          "sgs-onpolicy-grpo-prefilter-mv0.75-percentile-L128": ("MV ≥ 0.75", _TAB10[1], "--")}
KS = (1, 5, 8)


def save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--gold-percentile-dir", type=Path, required=True)
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    rows = []
    for label in SERIES:
        run = args.gold_percentile_dir if label == GOLD else args.results_dir / label
        if not (run / "final").is_dir():
            print(f"Skipping {run}: no final eval")
            continue
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, "kind": "periodic", **r}
                 for r in periodic_scores(run / "periodic", "sgs", task, train, task, val)]
        rows += [{"label": label, "kind": "final", "step": STEPS[-1], "split": "val", **r}
                 for r in final_scores(run / "final", val)]
    base = pd.DataFrame(final_scores(args.results_dir / "base" / "final", val))
    df = pd.DataFrame(rows)
    df.to_csv(args.results_dir / "sgs_label_acc.csv", index=False)

    df = df[(df["split"] == "val") & (df["kind"] == "periodic") & (df["step"] > 0)]
    title = ("Sorting L128, Qwen3-4B: SGS with simulated label accuracy p on synthetic problems\n"
             "(label gold w.p. p, else the most common wrong answer; k=8, percentile R_solve)")
    xticks = STEPS[1::2]

    fig, axes = plt.subplots(1, len(KS), figsize=(4.2 * len(KS), 4), sharey=True)
    for ax, k in zip(axes, KS):
        ax.axhline(base[(base["k"] == k) & (base["length"] == "all")]["pass"].item(), ls=":", color="gray",
                   label="Base")
        for label, (name, color, ls) in SERIES.items():
            d = df[(df["label"] == label) & (df["k"] == k) & (df["length"] == "all")].sort_values("step")
            ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2, ls=ls, color=color, label=name)
        ax.set(xlabel="Solver step", ylabel=f"Val pass@{k} (all lengths)", xticks=xticks, ylim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, args.results_dir / "sgs_label_acc")

    for k in KS:
        fig, axes = plt.subplots(4, 4, figsize=(14, 12), sharex=True, sharey=True)
        for ax, length in zip(axes.flat, LEVELS["sorting"]):
            sel = lambda d: d[(d["k"] == k) & (d["length"].astype(str) == str(length))]
            ax.axhline(sel(base)["pass"].item(), ls=":", color="gray", label="Base")
            for label, (name, color, ls) in SERIES.items():
                d = sel(df[df["label"] == label]).sort_values("step")
                ax.plot(d["step"], d["pass"], marker="o", markersize=2, lw=1.5, ls=ls, color=color, label=name)
            ax.set(title=f"L = {length}", xticks=xticks, ylim=(0, 1))
            ax.grid(alpha=0.25)
        for ax in axes[-1]:
            ax.set_xlabel("Solver step")
        for ax in axes[:, 0]:
            ax.set_ylabel(f"Val pass@{k}")
        axes[0, 0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{title}: val pass@{k} by list length", y=1.0)
        fig.tight_layout()
        save(fig, args.results_dir / f"sgs_label_acc_by_length_pass{k}")
    print(f"[plot] wrote {args.results_dir}/sgs_label_acc{{,_by_length_pass1,5,8}}.{{pdf,png}} and sgs_label_acc.csv")


if __name__ == "__main__":
    main()
