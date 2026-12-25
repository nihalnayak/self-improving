"""Sorting L128, 150 steps, mini-batch 32: SGS (REINFORCE½, learnability) vs. Simplified Self Play + REINFORCE½.

Val pass@1 (all lengths) vs. Solver step; solid = v1, dashed = v2 Conjecturer prompt. SGS uses the learnability
R_solve s(1-s) on all 0 < s < 1 ("-nocut" runs).
    main_mbs32_reinforce.{pdf,png}
Reads <dir>/main_mbs32.csv (visualize.sorting_main_mbs32) and <dir>/rsolve_main_mbs32.csv
(visualize.sorting_main_mbs32_rsolve).

Usage:
    python -m visualize.sorting_main_mbs32_reinforce \
        --results-dir files/results/sgs/sorting_main_mbs32_qwen3-4b_150steps_seed0
"""

import argparse
from pathlib import Path

import pandas as pd

from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import STEPS
from visualize.sorting_main_mbs32 import save

# label in main_mbs32.csv / rsolve_main_mbs32.csv -> (legend name, color, linestyle)
SERIES = {
    "reinforce/learnability/v1": ("SGS (REINFORCE½, learnability) v1", _TAB10[0], "-"),
    "reinforce/learnability/v2": ("SGS (REINFORCE½, learnability) v2", _TAB10[0], "--"),
    "calib-v1": ("Simplified Self Play + REINFORCE½ v1", _TAB10[6], "-"),
    "calib-v2": ("Simplified Self Play + REINFORCE½ v2", _TAB10[6], "--"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    args = ap.parse_args()

    main = pd.read_csv(args.results_dir / "main_mbs32.csv")
    df = pd.concat([main[main["kind"] == "periodic"], pd.read_csv(args.results_dir / "rsolve_main_mbs32.csv")])
    df = df[(df["split"] == "val") & (df["length"] == "all") & (df["k"] == 1)]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, (name, color, ls) in SERIES.items():
        d = df[df["label"] == label].sort_values("step")
        if d.empty:
            print(f"Skipping {label}: not in CSVs yet")
            continue
        ax.plot(d["step"], d["pass"], marker="o", markersize=3, lw=2, ls=ls, color=color, label=name)
    ax.set(xlabel="Solver step", ylabel="Val pass@1 (all lengths)", xticks=STEPS[::3],
           title="Sorting L128, Qwen3-4B, mini-batch 32")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, args.results_dir / "main_mbs32_reinforce")
    print(f"[plot] wrote {args.results_dir}/main_mbs32_reinforce.{{pdf,png}}")


if __name__ == "__main__":
    main()
