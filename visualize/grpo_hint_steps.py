"""Sorting L128, 150 steps: val accuracy (pass@1) over training steps of prompt-hint GRPO (K step 4 / 8) vs.
plain GRPO and base.

Periodic evals every 10 steps (one val sample per list, so pass@1). One subplot per val list length
(8, 16, ..., 128; 100 lists each). Base (dotted) is its final eval (8 samples per list).

Reads <results-dir>/periodic_scores.csv and final_validation_scores.csv (visualize.sort_steps_match_150).
Outputs (under --results-dir): grpo_hint_steps.{pdf,png}

Usage:
    python -m visualize.grpo_hint_steps --results-dir files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0
"""

import argparse
from pathlib import Path

import pandas as pd

from visualize.sort_curves import plt

STEPS = tuple(range(0, 151, 50))
LENGTHS = tuple(range(8, 129, 8))
# config -> (legend name, color); categorical slots 1-3 of the dataviz default palette
SERIES = {"L128": ("GRPO", "#257de0"),
          "L128-hint-step4": ("GRPO + prompt hints (K step 4)", "#f47230"),
          "L128-hint-step8": ("GRPO + prompt hints (K step 8)", "#00b894")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    args = ap.parse_args()

    periodic = pd.read_csv(args.results_dir / "periodic_scores.csv", dtype={"length": str})
    periodic = periodic[(periodic["split"] == "val") & (periodic["method"] == "grpo") & (periodic["k"] == 1)]
    final = pd.read_csv(args.results_dir / "final_validation_scores.csv", dtype={"length": str})
    base = final[(final["method"] == "base") & (final["k"] == 1)].set_index("length")["pass"]

    fig, axes = plt.subplots(4, 4, figsize=(13, 11), sharex=True, sharey=True)
    for ax, length in zip(axes.flat, LENGTHS):
        for config, (name, color) in SERIES.items():
            d = periodic[(periodic["config"] == config) & (periodic["length"] == str(length))].sort_values("step")
            ax.plot(d["step"], d["pass"], lw=2, marker="o", markersize=3, color=color, label=name)
        ax.axhline(base[str(length)], ls=":", lw=2, color="#555555", label="Base")
        ax.set(title=f"Length {length}", xticks=STEPS, ylim=(-0.02, 1.02))
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Solver step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Val accuracy (pass@1)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Sorting L128, Qwen3-4B: prompt-hint GRPO over training (150 steps), by val list length")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(args.results_dir / f"grpo_hint_steps.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.results_dir}/grpo_hint_steps.{{pdf,png}}")


if __name__ == "__main__":
    main()
