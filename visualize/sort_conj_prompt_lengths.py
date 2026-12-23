"""List-length and distinct-values-per-list distributions of Conjecturer rollouts per prompt (orig / new /
calib / calib_nopat / calib_v1) from `analysis.sort_conj_prompt_compare`'s samples.jsonl; the length panel also shows the requested N
(shared by the calib prompts).
Writes conj_lengths.png / .pdf to --results-dir.

Usage:
    python -m visualize.sort_conj_prompt_lengths
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=Path("files/results/analysis/sort_conj_prompt_compare"))
    args = ap.parse_args()

    with (args.results_dir / "samples.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    df = pd.DataFrame([{"prompt": r["prompt"], "length": len(r["list"]), "distinct": len(set(r["list"]))}
                       for r in rows if r["list"]])
    req = pd.DataFrame([{"prompt": "requested N", "length": r["n_req"]} for r in rows if r["prompt"] == "calib"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, d, col, xlabel in ((axes[0], pd.concat([df, req]), "length", "Conjectured list length"),
                               (axes[1], df, "distinct", "Distinct values per list")):
        sns.histplot(d, x=col, hue="prompt", binwidth=8, binrange=(0, -(-d[col].max() // 8) * 8),
                     multiple="dodge", shrink=0.8, ax=ax)
        ax.axvline(128, ls=":", color="gray")   # target (L128) length
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Rollouts")
    fig.suptitle(f"Conjecturer lists ({len(df)} parsed of {len(rows)} rollouts)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.results_dir / f"conj_lengths.{ext}", dpi=300, bbox_inches="tight")

    # list length only, one series per prompt (no requested N)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(df, x="length", hue="prompt", binwidth=8, binrange=(0, -(-df["length"].max() // 8) * 8),
                 multiple="dodge", shrink=0.8, ax=ax)
    ax.axvline(128, ls=":", color="gray")   # target (L128) length
    ax.set_xlabel("Conjectured list length")
    ax.set_ylabel("Rollouts")
    ax.set_title(f"Conjecturer list length by prompt ({len(df)} parsed of {len(rows)} rollouts)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.results_dir / f"conj_lengths_by_prompt.{ext}", dpi=300, bbox_inches="tight")
    print(df.groupby("prompt")[["length", "distinct"]].describe().to_string())


if __name__ == "__main__":
    main()
