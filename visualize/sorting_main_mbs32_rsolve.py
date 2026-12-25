"""Sorting L128, 150 steps, mini-batch 32: Conjecturer R_solve sweep for SGS (REINFORCE½), SGS (GRPO) and SGS (GRPO½).

One panel per R_solve (percentile 1-s on 0 < s <= p70; learnability s(1-s) and rzero 1-2|s-0.5| on all
0 < s < 1, "-nocut" runs). Colour = SGS (REINFORCE½) (sgs.sgs_simple) vs. SGS (GRPO)
(sgs.sgs_onpolicy_grpo_prefilter, SGS-matched Conjecturer) vs. SGS (GRPO½) (same, --solve-rate-max 0.5: groups
with s > 0.5 get zero advantage); solid = v1, dashed = v2 Conjecturer prompt.
GRPO L128 (black, sorting_matched sweep) and Base (gray dotted) are in every panel.
    rsolve_main_mbs32.{pdf,png}   val pass@1 (all lengths) vs. step 0..150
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
from visualize.sorting_main_mbs32 import save

R_SOLVE = {"percentile": "Percentile", "learnability": "Learnability", "rzero": "R-Zero"}
METHODS = {"reinforce": ("SGS (REINFORCE½)", _TAB10[0]), "grpo": ("SGS (GRPO)", _TAB10[1]),
           "grpo-half": ("SGS (GRPO½)", _TAB10[3])}


def run_dir(r, method, r_solve, v):
    """Results subdir of one run; percentile runs are the original (untagged) ones."""
    tag = "" if r_solve == "percentile" else f"{r_solve}-nocut-"
    if method == "reinforce":
        return r / f"sgs-reinforce-half-{tag}conjv{v}-mbs32-L128"
    return r / f"sgs-{method}-conjmatch-{tag}v{v}-L128"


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
    for method in METHODS:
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

    df = df[df["k"] == 1]
    base1 = base[(base["k"] == 1) & (base["length"] == "all")]["pass"].item()
    fig, axes = plt.subplots(1, len(R_SOLVE), figsize=(4.2 * len(R_SOLVE), 4), sharey=True)
    for ax, (r_solve, title) in zip(axes, R_SOLVE.items()):
        ax.axhline(base1, ls=":", color="gray", label="Base")
        d = df[df["label"] == "grpo"].sort_values("step")
        ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2, color="black", label="GRPO")
        for method, (name, color) in METHODS.items():
            for v in ("v1", "v2"):
                d = df[df["label"] == f"{method}/{r_solve}/{v}"].sort_values("step")
                if len(d):
                    ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2,
                            ls="-" if v == "v1" else "--", color=color, label=f"{name} {v}")
        ax.set(title=title, xticks=STEPS[::3], xlabel="Solver step")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Val pass@1 (all lengths)")
    fig.suptitle("Sorting L128, Qwen3-4B, mini-batch 32: Conjecturer R_solve (solid v1, dashed v2 prompt)")
    fig.tight_layout()
    save(fig, r / "rsolve_main_mbs32")
    print(f"[plot] wrote {r}/rsolve_main_mbs32.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
