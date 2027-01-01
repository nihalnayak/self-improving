"""Distributions of Conjecturer problems per RG task under the open and explicit prompts, from
`analysis.rg_conj_prompt_compare`'s <task>/samples.jsonl (the RG counterpart of visualize.sort_conj_prompt_lengths).

conj_dist.png / .pdf: one row per task. Column 1: ladder cell of the parsed problems (open, explicit) and the
cells the explicit prompt requested; columns 2-3: the task's two main size features, with the targets' median
as a dotted line. calib_weights.png / .pdf: base Solver calibration pass@1 per cell (line) and the explicit
prompt's sampling weight p (1 - p) (bars).

Usage:
    python -m visualize.rg_conj_prompt_dist
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# task -> the two size features plotted (key in samples' `features`, axis label, histogram bin width)
FEATURES = {"sorting": [("count", "List length", 8), ("max_value", "Max value", 500)],
            "rg_countdown": [("count", "#numbers", 1), ("max_value", "Max value", 20)],
            "dice": [("count", "#dice", 1), ("max_value", "Max die sides", 2)],
            "rg_lcm": [("count", "#integers", 1), ("max_digits", "Max digits", 1)],
            "string_manipulation": [("count", "#rules", 1), ("string_len", "String length", 25)]}
HUE = ["open", "explicit", "requested"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=Path("files/results/analysis/rg_conj_prompt_compare"))
    args = ap.parse_args()

    tasks = [t for t in FEATURES if (args.results_dir / t / "samples.jsonl").exists()]
    fig, axes = plt.subplots(len(tasks), 3, figsize=(15, 3.2 * len(tasks)), squeeze=False)
    palette = dict(zip(HUE, sns.color_palette(n_colors=3)))
    for row, t in zip(axes, tasks):
        with (args.results_dir / t / "samples.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        ok = [r for r in rows if r["problem"]]
        cells = pd.DataFrame([{"series": r["prompt"], "value": r["level"]} for r in ok]
                             + [{"series": "requested", "value": r["n_req"]} for r in rows if r["prompt"] == "explicit"])
        sns.histplot(cells, x="value", hue="series", hue_order=HUE, palette=palette, discrete=True,
                     multiple="dodge", shrink=0.8, ax=row[0])
        row[0].set_xlabel("Ladder cell of the problem")
        n = {p: sum(r["prompt"] == p for r in rows) for p in ("open", "explicit")}
        k = {p: sum(r["prompt"] == p for r in ok) for p in ("open", "explicit")}
        exp = [r for r in ok if r["prompt"] == "explicit"]
        on_cell = np.mean([r["level"] == r["n_req"] for r in exp]) if exp else float("nan")
        row[0].set_title(f"{t}: open {k['open']}/{n['open']} parsed, explicit {k['explicit']}/{n['explicit']}, "
                         f"on-cell {on_cell:.0%}", loc="left", fontsize=10)
        for ax, (key, label, bw) in zip(row[1:], FEATURES[t]):
            d = pd.DataFrame([{"series": r["prompt"], "value": r["features"][key]} for r in ok])
            if not d.empty:
                sns.histplot(d, x="value", hue="series", hue_order=HUE[:2], palette=palette, binwidth=bw,
                             discrete=bw == 1, multiple="dodge", shrink=0.8, ax=ax)
            ax.axvline(np.median([r["target_features"][key] for r in rows]), ls=":", color="gray")  # targets
            ax.set_xlabel(label)
        for ax in row:
            ax.set_ylabel("Rollouts")
    fig.suptitle("Conjecturer problems by prompt (dotted: median of the targets)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.results_dir / f"conj_dist.{ext}", dpi=300, bbox_inches="tight")

    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        c = pd.read_csv(args.results_dir / t / "calib_pass1.csv")
        ax.bar(c["level"], c["weight"], color="lightgray", label="weight p(1-p)")
        ax.plot(c["level"], c["pass1"], marker="o", label="pass@1")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Ladder cell")
        ax.set_title(t)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Base Solver calibration and explicit-prompt cell weights")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.results_dir / f"calib_weights.{ext}", dpi=300, bbox_inches="tight")
    for t in tasks:
        print(pd.read_csv(args.results_dir / t / "summary.csv").round(3).T.to_string())


if __name__ == "__main__":
    main()
