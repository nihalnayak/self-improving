"""Validation accuracy of the 150-step SGS pre-filter sweep: R_solve (rows) x synthetic verifier (lines)."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import LEVELS, NOUNS, final_scores, key, periodic_scores

CONFIG = {"sorting": "L128", "lcm_wo_coprime": "L32", "preorder": "L128"}   # hardest train level
VERIFIERS = {"gold": ("Gold verifier", None, _TAB10[2]),      # (label, mv_ratio, color)
             "mv0.5": ("MV ≥ 0.5", 0.5, _TAB10[0]),
             "mv0.75": ("MV ≥ 0.75", 0.75, _TAB10[1]),
             "mv-calib": ("MV × conf", None, _TAB10[3]),
             "mv-calib-synthonly": ("MV × conf, synth only", None, _TAB10[4])}
R_SOLVES = {"percentile": "Percentile", "learnability": "Learnability", "rzero": "R-Zero"}
PANELS = (("progress", 1), ("final", 1), ("final", 5), ("final", 8))
PREFIX = "sgs-onpolicy-grpo-prefilter"


def run_dir(args, verifier, r_solve):
    if verifier == "gold" and r_solve == "percentile" and args.gold_percentile_dir:
        return args.gold_percentile_dir
    suffix = "-150steps" if verifier == "mv-calib-synthonly" else ""   # named by the steps sweep
    return args.results_dir / f"{PREFIX}-{verifier}-{r_solve}-{CONFIG[args.task]}{suffix}"


def plot(results, periodic, final, *, task):
    fig, axes = plt.subplots(len(R_SOLVES), len(PANELS), figsize=(4 * len(PANELS), 3.3 * len(R_SOLVES)),
                             sharey=True, squeeze=False)
    train_noun, val_noun = NOUNS[task]
    base = final[final["method"] == "base"]
    for r, (row, (r_solve, r_name)) in enumerate(zip(axes, R_SOLVES.items())):
        for ax, (kind, k) in zip(row, PANELS):
            progress = kind == "progress"
            x = "step" if progress else "length"
            frame = periodic if progress else final
            for verifier, (name, _, color) in VERIFIERS.items():
                rows = frame[(frame["method"] == f"{verifier}-{r_solve}") & (frame["k"] == k)]
                rows = rows[rows["length"].eq("all") if progress else rows["length"].ne("all")].sort_values(x)
                ax.plot(rows[x], rows["pass"], marker="o", markersize=3, lw=2, color=color, label=name)
            b = base[base["k"] == k]
            if progress:
                ax.axhline(b.loc[b["length"] == "all", "pass"].item(), ls=":", color="gray", label="Base")
            else:
                b = b[b["length"].ne("all")].sort_values("length")
                ax.plot(b["length"], b["pass"], ls=":", marker="o", markersize=3, color="gray", label="Base")
            ax.set_xticks(range(0, 151, 30) if progress else LEVELS[task])
            if not progress:
                ax.tick_params(axis="x", labelrotation=45)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.25)
            if r == 0:
                ax.set_title(f"Val pass@{k} over training" if progress else f"Final val pass@{k}")
            if r == len(R_SOLVES) - 1:
                ax.set_xlabel("Solver optimizer step" if progress else f"Validation {val_noun}")
        row[0].set_ylabel(f"R_solve: {r_name}\nvalidation pass@k")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f"Train {train_noun}: {CONFIG[task].removeprefix('L')}", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(results / f"validation_rsolve_mv.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_gold(results, final, *, task):
    """Gold verifier only: final val pass@1 vs. difficulty, one line per R_solve."""
    train_noun, val_noun = NOUNS[task]
    final = final[(final["k"] == 1) & final["length"].ne("all")]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for (r_solve, r_name), color in zip(R_SOLVES.items(), (_TAB10[2], _TAB10[4], _TAB10[5])):
        rows = final[final["method"] == f"gold-{r_solve}"].sort_values("length")
        ax.plot(rows["length"], rows["pass"], marker="o", markersize=3, lw=2, color=color, label=r_name)
    b = final[final["method"] == "base"].sort_values("length")
    ax.plot(b["length"], b["pass"], ls=":", marker="o", markersize=3, color="gray", label="Base")
    ax.set_xticks(LEVELS[task])
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.set_xlabel(f"Validation {val_noun}")
    ax.set_ylabel("Final val pass@1")
    ax.set_title(f"Gold verifier, train {train_noun}: {CONFIG[task].removeprefix('L')}")
    ax.legend(title="R_solve", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(results / f"validation_rsolve_gold.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(CONFIG), required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gold-percentile-dir", type=Path,
                        help="result dir of an earlier gold/percentile run to reuse (sorting)")
    args = parser.parse_args()
    results = args.results_dir
    val_task = TASKS[args.task]
    val = {key(p): (p, val_task.level(p)) for p in val_task.load(str(args.validation))}
    if Counter(level for _, level in val.values()) != {level: 100 for level in LEVELS[args.task]}:
        raise ValueError(f"Expected 100 distinct validation examples at each level in {LEVELS[args.task]}")

    periodic, final = [], []
    for verifier, (_, mv_ratio, _) in VERIFIERS.items():
        for r_solve in R_SOLVES:
            directory = run_dir(args, verifier, r_solve)
            if not (directory / "final").is_dir():
                print(f"Skipping {directory}: no final eval")
                continue
            run_args = json.loads((directory / "periodic" / "args.json").read_text())
            got = (run_args["r_solve"], run_args.get("mv_ratio"))
            if got != (r_solve, mv_ratio):
                raise ValueError(f"{directory}: expected (r_solve, mv_ratio)={(r_solve, mv_ratio)}, got {got}")
            task = TASKS[run_args["task"]]
            train = task.load(run_args["dataset"])
            if len({key(p) for p in train}) != 1000:
                raise ValueError(f"Expected 1,000 distinct training examples for {directory}")
            method = f"{verifier}-{r_solve}"
            periodic += [{"method": method, **row}
                         for row in periodic_scores(directory / "periodic", method, task, train, val_task, val)]
            final += [{"method": method, **row} for row in final_scores(directory / "final", val)]
    final += [{"method": "base", **row} for row in final_scores(results / "base" / "final", val)]
    periodic_df, final_df = pd.DataFrame(periodic), pd.DataFrame(final)
    periodic_df.to_csv(results / "periodic_scores.csv", index=False)
    final_df.to_csv(results / "final_validation_scores.csv", index=False)
    overall_val = periodic_df[(periodic_df["split"] == "val") & (periodic_df["length"] == "all")]
    plot(results, overall_val, final_df, task=args.task)
    plot_gold(results, final_df, task=args.task)


if __name__ == "__main__":
    main()
