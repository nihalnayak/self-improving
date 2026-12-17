"""Validation accuracy on sorting L128 (percentile R_solve): gold / MV thresholds vs. MV × conf (and its (0.1, 0.9) conf band and synth-only Solver variants) and the verifier-probe synth-only run at 50/100/150 steps, plus GRPO on the probe's 160-problem calibration set."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import LEVELS, NOUNS, final_scores, key, periodic_scores

P = "sgs-onpolicy-grpo-prefilter"
SERIES = {  # result-dir name under --results-dir -> (label, color, Solver steps)
    "gold": ("Gold verifier", _TAB10[2], 150),   # dir from --gold-percentile-dir
    f"{P}-mv0.5-percentile-L128": ("MV ≥ 0.5", _TAB10[0], 150),
    f"{P}-mv0.75-percentile-L128": ("MV ≥ 0.75", _TAB10[1], 150),
    f"{P}-mv-calib-percentile-L128-50steps": ("MV × conf (50 steps)", "#fcae91", 50),
    f"{P}-mv-calib-percentile-L128-100steps": ("MV × conf (100 steps)", "#fb6a4a", 100),
    f"{P}-mv-calib-percentile-L128": ("MV × conf (150 steps)", "#cb181d", 150),
    f"{P}-mv-band0.1-0.9-percentile-L128-50steps": ("MV × conf band (50 steps)", "#bcbddc", 50),
    f"{P}-mv-band0.1-0.9-percentile-L128-100steps": ("MV × conf band (100 steps)", "#756bb1", 100),
    f"{P}-mv-calib-synthonly-percentile-L128-50steps": ("MV × conf, synth only (50 steps)", "#a1d99b", 50),
    f"{P}-mv-calib-synthonly-percentile-L128-100steps": ("MV × conf, synth only (100 steps)", "#41ab5d", 100),
    f"{P}-mv-calib-synthonly-percentile-L128-150steps": ("MV × conf, synth only (150 steps)", "#006d2c", 150),
    f"{P}-mv-calib-synthonly-calibk32-percentile-L128-150steps": ("MV × conf, synth only, calib k=32 (150 steps)", "#000000", 150),
    f"{P}-probe-synthonly-percentile-L128-150steps": ("Verifier probe, synth only (150 steps)", _TAB10[5], 150),
    "grpo-calib160-150steps": ("GRPO on calib set (150 steps)", _TAB10[9], 150),
}
PANELS = (("progress", 1), ("final", 1), ("final", 5), ("final", 8))


def plot(results, periodic, final):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.6), sharey=True)
    train_noun, val_noun = NOUNS["sorting"]
    base = final[final["method"] == "base"]
    for ax, (kind, k) in zip(axes, PANELS):
        progress = kind == "progress"
        x = "step" if progress else "length"
        frame = periodic if progress else final
        for name, (label, color, _) in SERIES.items():
            rows = frame[(frame["method"] == name) & (frame["k"] == k)]
            rows = rows[rows["length"].eq("all") if progress else rows["length"].ne("all")].sort_values(x)
            ax.plot(rows[x], rows["pass"], marker="o", markersize=3, lw=2, color=color, label=label)
        b = base[base["k"] == k]
        if progress:
            ax.axhline(b.loc[b["length"] == "all", "pass"].item(), ls=":", color="gray", label="Base")
        else:
            b = b[b["length"].ne("all")].sort_values("length")
            ax.plot(b["length"], b["pass"], ls=":", marker="o", markersize=3, color="gray", label="Base")
        ax.set_xticks(range(0, 151, 30) if progress else LEVELS["sorting"])
        if not progress:
            ax.tick_params(axis="x", labelrotation=45)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
        ax.set_title(f"Val pass@{k} over training" if progress else f"Final val pass@{k}")
        ax.set_xlabel("Solver optimizer step" if progress else f"Validation {val_noun}")
    axes[0].set_ylabel("Validation pass@k")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Sorting, train {train_noun}: 128, percentile R_solve", y=1.0)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    for ext in ("png", "pdf"):
        fig.savefig(results / f"validation_mv_calib_steps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gold-percentile-dir", type=Path, required=True)
    args = parser.parse_args()
    results = args.results_dir
    task = TASKS["sorting"]
    val = {key(p): (p, task.level(p)) for p in task.load(str(args.validation))}
    if Counter(level for _, level in val.values()) != {level: 100 for level in LEVELS["sorting"]}:
        raise ValueError(f"Expected 100 distinct validation examples at each level in {LEVELS['sorting']}")

    periodic, final = [], []
    for name, (_, _, steps) in SERIES.items():
        directory = args.gold_percentile_dir if name == "gold" else results / name
        if not (directory / "final").is_dir():
            print(f"Skipping {directory}: no final eval")
            continue
        run_args = json.loads((directory / "periodic" / "args.json").read_text())
        if name.startswith("grpo-"):   # sgs.solver_simple run: no R_solve / Solver-step budget in args.json
            method = "grpo"
        else:
            if (run_args["r_solve"], run_args["max_solver_steps"]) != ("percentile", steps):
                raise ValueError(f"{directory}: expected percentile R_solve, {steps} steps")
            method = name
        train = task.load(run_args["dataset"])
        periodic += [{"method": name, **row}
                     for row in periodic_scores(directory / "periodic", method, task, train, task, val,
                                                   steps=range(0, steps + 1, 10))]
        final += [{"method": name, **row} for row in final_scores(directory / "final", val)]
    final += [{"method": "base", **row} for row in final_scores(results / "base" / "final", val)]
    periodic_df, final_df = pd.DataFrame(periodic), pd.DataFrame(final)
    periodic_df.to_csv(results / "mv_calib_steps_periodic_scores.csv", index=False)
    final_df.to_csv(results / "mv_calib_steps_final_scores.csv", index=False)
    plot(results, periodic_df[(periodic_df["split"] == "val") & (periodic_df["length"] == "all")], final_df)


if __name__ == "__main__":
    main()
