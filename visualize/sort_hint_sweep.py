"""Qwen3-4B pass rate vs. number of revealed numbers, with the hinted-SGS Solver prompts (prefix / masked hints),
on 8 lists each from the L128 and L64 train sets.

One subplot per (train length, hint type); one thin gray line per list and the mean over lists in bold.
Prefix: 8 responses per (list, m); masked: 5 random masks x 8 responses, pooled.

Reads <results-dir>/L{L}_{prefix,masked}/Qwen3-4B/samples.jsonl (misc.sort_hint_calibrate, see
files/scripts/misc/sort_hint_sweep_sgs.sbatch). Outputs (under --results-dir): hint_sweep.{pdf,png},
hint_sweep.csv (pass rate per L, hint, list, m).

Usage:
    python -m visualize.sort_hint_sweep --results-dir files/results/sorting_hints_sweep/sgs_hinted
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from visualize.sort_curves import plt

LENGTHS = (128, 64)
HINTS = {"prefix": ("Prefix hints", "#f47230", "8 responses"),
         "masked": ("Masked hints", "#00b894", "5 masks x 8 responses")}   # as in visualize/sgs_hinted.py


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--model", default="Qwen3-4B")
    args = ap.parse_args()

    rows = []
    for L in LENGTHS:
        for hint in HINTS:
            with open(args.results_dir / f"L{L}_{hint}" / args.model / "samples.jsonl") as f:
                for line in f:
                    r = json.loads(line)
                    rows += [{"L": L, "hint": hint, "list_id": r["list_id"], "m": r["k"], "correct": float(c)}
                             for c in r["correct"]]
    df = (pd.DataFrame(rows).groupby(["L", "hint", "list_id", "m"], as_index=False)
          .agg(n=("correct", "size"), pass_rate=("correct", "mean")))
    df.to_csv(args.results_dir / "hint_sweep.csv", index=False)

    fig, axes = plt.subplots(len(LENGTHS), len(HINTS), figsize=(11, 7.5), sharey=True)
    for row, L in enumerate(LENGTHS):
        for col, (hint, (name, color, n)) in enumerate(HINTS.items()):
            ax = axes[row, col]
            d = df[(df["L"] == L) & (df["hint"] == hint)]
            for i, (_, g) in enumerate(d.groupby("list_id")):
                ax.plot(g["m"], g["pass_rate"], lw=1, color="#b0b0b0", label="One list" if i == 0 else None)
            mean = d.groupby("m")["pass_rate"].mean()
            ax.plot(mean.index, mean.values, lw=2.5, color=color, label=f"Mean over {d['list_id'].nunique()} lists")
            ax.set(title=f"L{L}, {name.lower()} ({n} per list and m)", xlim=(0, L - 1), ylim=(-0.02, 1.02),
                   xlabel="Numbers revealed in the hint (m)")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, loc="upper left")
        axes[row, 0].set_ylabel("Pass rate (exact sorted list)")
    fig.suptitle(f"{args.model}, hinted-SGS Solver prompts: pass rate vs. hint size (temperature 1.0)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.results_dir / f"hint_sweep.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.results_dir}/hint_sweep.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
