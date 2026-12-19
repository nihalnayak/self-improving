"""Sorting L128 / L64, 50 Solver steps: hinted self-play (sgs_hinted.train; prefix / masked hints, with and
without optimizer reset) vs. plain GRPO and base, val pass@1 over training, one subplot per val list length.

Periodic evals (no hints) at Solver steps 0, 10, ..., 50 draw one val sample per list, so pass@1. L128: all
val lengths (8..128, 4x4 grid); L64: lengths 8..64 (2x4 grid). Plain GRPO is steps 0-50 of the 150-step
sweep (L128) or the prefix-reward experiment's gold GRPO run (L64); Base (dotted) is its final eval
(8 samples per list).

Reads <results-dir>/<label>/{periodic/eval_samples,final} (eval_sorting_qwen3_4b_150steps.sbatch).
Outputs (under --results-dir): sgs_hinted_{L128,L64}.{pdf,png}; sgs_hinted.csv (periodic pass@1 and
final val pass@1/5/8 at step 50, all 16 lengths, per run).

Usage:
    python -m visualize.sgs_hinted --results-dir files/results/sgs/sorting_sgs_hinted_qwen3-4b_seed0
"""

import argparse
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import plt
from visualize.sort_steps_match_150 import final_scores, json_rows, key

STEPS = tuple(range(0, 51, 10))
LENGTHS = {"L128": tuple(range(8, 129, 8)), "L64": tuple(range(8, 65, 8))}
GRID = {"L128": (4, 4), "L64": (2, 4)}
# hint type -> (legend name, color); categorical slots 2-3 of the dataviz default palette (GRPO keeps slot 1)
HINTS = {"prefix": ("Hinted SGS, prefix hints", "#f47230"),
         "masked": ("Hinted SGS, masked hints", "#00b894")}
GRPO_COLOR, BASE_COLOR = "#257de0", "#555555"


def periodic(run, val):
    """Val pass@1 per length (and all) at each periodic eval of one sgs_hinted run."""
    levels = {k: level for k, (_, level) in val.items()}
    for step in STEPS:
        rows = [r for r in json_rows(run / "periodic" / "eval_samples" / f"step_{step:04d}.jsonl")
                if r["split"] == "val"]
        if {key(r["list"]) for r in rows} != levels.keys() or len(rows) != len(levels):
            raise ValueError(f"{run}: step {step}: expected one val sample per list")
        df = pd.DataFrame({"length": [str(levels[key(r["list"])]) for r in rows],
                           "correct": [float(r["correct"]) for r in rows]})
        for length, d in [*df.groupby("length"), ("all", df)]:
            yield {"step": step, "k": 1, "length": length, "count": len(d), "pass": d["correct"].mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--sweep-dir", type=Path,
                    default=Path("files/results/sgs/sorting_matched_qwen3-4b_150steps_seed0"))
    ap.add_argument("--prefix-dir", type=Path,
                    default=Path("files/results/sgs/sorting_grpo_prefix_qwen3-4b_50steps_seed0"))
    ap.add_argument("--validation", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    args = ap.parse_args()

    sorting = TASKS["sorting"]
    val = {key(p): (p, sorting.level(p)) for p in sorting.load(str(args.validation))}
    rows = []
    for config in LENGTHS:
        for hint in HINTS:
            for reset in (False, True):
                label = f"sgs-hinted-{hint}-{config}" + ("-reset" if reset else "")
                run = args.results_dir / label
                common = {"config": config, "label": label, "hint": hint, "reset": reset}
                rows += [{**common, "kind": "periodic", **r} for r in periodic(run, val)]
                rows += [{**common, "kind": "final", "step": STEPS[-1], **r}
                         for r in final_scores(run / "final", val)]
    new = pd.DataFrame(rows)
    new.to_csv(args.results_dir / "sgs_hinted.csv", index=False)
    print(f"[csv] wrote {args.results_dir}/sgs_hinted.csv")

    # plain GRPO (periodic pass@1, steps 0-50) and base (final pass@1)
    sweep = pd.read_csv(args.sweep_dir / "periodic_scores.csv", dtype={"length": str})
    sweep = sweep[(sweep["config"] == "L128") & (sweep["method"] == "grpo") & (sweep["split"] == "val")
                  & (sweep["k"] == 1) & (sweep["step"] <= STEPS[-1])]
    prefix = pd.read_csv(args.prefix_dir / "grpo_prefix.csv", dtype={"length": str})
    prefix = prefix[(prefix["label"] == "grpo-gold-L64-50steps") & (prefix["kind"] == "periodic")
                    & (prefix["split"] == "val") & (prefix["k"] == 1)]
    grpo = {"L128": sweep, "L64": prefix}
    final = pd.read_csv(args.sweep_dir / "final_validation_scores.csv", dtype={"length": str})
    base = final[(final["method"] == "base") & (final["k"] == 1)].set_index("length")["pass"]

    curves = new[(new["kind"] == "periodic") & (new["k"] == 1)]
    for config, lengths in LENGTHS.items():
        nrows, ncols = GRID[config]
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.25 * ncols, 2.75 * nrows),
                                 sharex=True, sharey=True)
        for ax, length in zip(axes.flat, lengths):
            L = str(length)
            d = grpo[config][grpo[config]["length"] == L].sort_values("step")
            ax.plot(d["step"], d["pass"], lw=2, marker="o", markersize=3, color=GRPO_COLOR, label="GRPO")
            for hint, (name, color) in HINTS.items():
                for reset in (False, True):
                    d = curves[(curves["config"] == config) & (curves["hint"] == hint)
                               & (curves["reset"] == reset) & (curves["length"] == L)].sort_values("step")
                    ax.plot(d["step"], d["pass"], lw=2, marker="o", markersize=3, color=color,
                            ls="--" if reset else "-", label=name + (" + optimizer reset" if reset else ""))
            ax.axhline(base[L], ls=":", lw=2, color=BASE_COLOR, label="Base")
            ax.set(title=f"Length {length}", xticks=STEPS, ylim=(-0.02, 1.02))
            ax.grid(alpha=0.25)
        for ax in axes[-1]:
            ax.set_xlabel("Solver step")
        for ax in axes[:, 0]:
            ax.set_ylabel("Val accuracy (pass@1)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f"Sorting {config}, Qwen3-4B: hinted self-play over training (50 Solver steps), "
                     "by val list length")
        fig.tight_layout()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
        for ext in ("pdf", "png"):
            fig.savefig(args.results_dir / f"sgs_hinted_{config}.{ext}", dpi=300, bbox_inches="tight")
        print(f"[plot] wrote {args.results_dir}/sgs_hinted_{config}.{{pdf,png}}")


if __name__ == "__main__":
    main()
