"""Sorting L128, 150 steps, mini-batch 32: Conjecturer R_solve sweep for SGS (REINFORCE½) and SGS (GRPO).

Rows: SGS (REINFORCE½) (sgs.sgs_simple) and SGS (GRPO) (sgs.sgs_onpolicy_grpo_prefilter, SGS-matched
Conjecturer). Colour = R_solve (percentile 1-s, learnability s(1-s), rzero 1-2|s-0.5|); solid = v1, dashed = v2
Conjecturer prompt. GRPO L128 (black, sorting_matched sweep) and Base (gray dotted) are in every panel.
    rsolve_main_mbs32.{pdf,png}   val pass@1 / pass@5 / pass@8 (all lengths) vs. step 0..150
    rsolve_main_mbs32.csv         periodic val scores
Reads <dir>/{periodic,final} written by eval_rsolve_mv_qwen3_4b_150steps.sbatch.

Usage:
    python -m visualize.sorting_main_mbs32_rsolve \
        --results-dir files/results/sgs/sorting_main_mbs32_qwen3-4b_150steps_seed0 \
        --matched-dir files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import STEPS, final_scores, key, periodic_scores
from visualize.sorting_main_mbs32 import KS, save

R_SOLVE = {"percentile": _TAB10[0], "learnability": _TAB10[1], "rzero": _TAB10[2]}


def run_dir(r, method, r_solve, v):
    """Results subdir of one run; percentile runs are the original (untagged) ones."""
    tag = "" if r_solve == "percentile" else f"{r_solve}-"
    if method == "reinforce":
        return r / f"sgs-reinforce-half-{tag}conjv{v}-mbs32-L128"
    return r / f"sgs-grpo-conjmatch-{tag}v{v}-L128"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--matched-dir", type=Path, required=True,
                    help="sorting_matched 150-step sweep (grpo-L128)")
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    r = args.results_dir
    # label -> (run dir, periodic format)
    series = {"grpo": (args.matched_dir / "grpo-L128", "grpo")}
    for method in ("reinforce", "grpo"):
        for r_solve in R_SOLVE:
            for v in (1, 2):
                series[f"{method}/{r_solve}/v{v}"] = (run_dir(r, method, r_solve, v), "sgs")

    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    rows = []
    for label, (run, fmt) in series.items():
        if not (run / "final").is_dir():
            print(f"Skipping {run}: no final eval")
            continue
        train = task.load(json.loads((run / "periodic" / "args.json").read_text())["dataset"])
        rows += [{"label": label, **row}
                 for row in periodic_scores(run / "periodic", fmt, task, train, task, val)]
    base = pd.DataFrame(final_scores(r / "base" / "final", val))
    df = pd.DataFrame(rows)
    df = df[(df["split"] == "val") & (df["length"] == "all")]
    df.to_csv(r / "rsolve_main_mbs32.csv", index=False)

    titles = {"reinforce": "SGS (REINFORCE½)", "grpo": "SGS (GRPO)"}
    fig, axes = plt.subplots(2, len(KS), figsize=(4.2 * len(KS), 7.5), sharey=True, sharex=True)
    for row, method in zip(axes, titles):
        for ax, k in zip(row, KS):
            ax.axhline(base[(base["k"] == k) & (base["length"] == "all")]["pass"].item(), ls=":",
                       color="gray", label="Base")
            for label in [l for l in df["label"].unique() if l == "grpo" or l.startswith(f"{method}/")]:
                d = df[(df["label"] == label) & (df["k"] == k)].sort_values("step")
                if label == "grpo":
                    color, ls, name = "black", "-", "GRPO"
                else:
                    _, r_solve, v = label.split("/")
                    color, ls, name = R_SOLVE[r_solve], "-" if v == "v1" else "--", f"{r_solve} ({v})"
                ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2, ls=ls, color=color, label=name)
            ax.set(title=f"{titles[method]}: pass@{k}", xticks=STEPS[::3], ylim=(0, 1))
            ax.grid(alpha=0.25)
        row[0].set_ylabel("Val pass@k (all lengths)")
        row[0].legend(frameon=False, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Solver step")
    fig.suptitle("Sorting L128, Qwen3-4B, mini-batch 32: Conjecturer R_solve (solid v1, dashed v2 prompt)")
    fig.tight_layout()
    save(fig, r / "rsolve_main_mbs32")
    print(f"[plot] wrote {r}/rsolve_main_mbs32.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
