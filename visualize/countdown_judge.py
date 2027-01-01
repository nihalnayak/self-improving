"""Countdown solvability judge vs exhaustive ground truth, from `analysis.countdown_judge`'s samples.jsonl.

judge_scores.png / .pdf: one row per condition (thinking off / on). Column 1: judge score 0-5 per sample, by
ground truth; column 2: mean score by number count, one line per ground-truth class (95% CI); column 3: ROC of
the per-problem mean score, with the score <= 2 -> impossible cut marked.

Usage:
    python -m visualize.countdown_judge
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def roc(scores, labels):
    """(fpr, tpr) over thresholds "score >= t -> solvable", highest t first."""
    ts = np.r_[np.inf, np.sort(np.unique(scores))[::-1]]
    return ([float((scores[~labels] >= t).mean()) for t in ts], [float((scores[labels] >= t).mean()) for t in ts])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=Path("files/results/analysis/countdown_judge"))
    args = ap.parse_args()

    df = pd.read_json(args.results_dir / "samples.jsonl", lines=True)
    df["truth"] = np.where(df["solvable"], "solvable", "impossible")
    df["numbers"] = df["n_count"].clip(upper=7).map(lambda k: "7+" if k == 7 else str(k))
    summary = pd.read_csv(args.results_dir / "summary.csv")
    conds = list(dict.fromkeys(df["condition"]))
    palette = {"impossible": "tab:red", "solvable": "tab:blue"}
    fig, axes = plt.subplots(len(conds), 3, figsize=(15, 3.6 * len(conds)), squeeze=False)
    for row, cond in zip(axes, conds):
        d = df[df["condition"] == cond]
        ok = d[d["score"].notna()]
        sns.histplot(ok, x="score", hue="truth", hue_order=list(palette), palette=palette, discrete=True,
                     multiple="dodge", shrink=0.8, ax=row[0])
        row[0].set_xlabel("Judge solvability score (0 impossible, 5 solvable)")
        row[0].set_ylabel("Judge samples")
        order = sorted(ok["numbers"].unique(), key=lambda s: int(s.rstrip("+")))
        sns.pointplot(ok, x="numbers", y="score", hue="truth", hue_order=list(palette), palette=palette,
                      order=order, errorbar=("ci", 95), dodge=0.2, ax=row[1])
        row[1].set_ylim(-0.2, 5.2)
        row[1].set_xlabel("Numbers in the problem")
        row[1].set_ylabel("Mean judge score")
        per = ok.groupby("problem").agg(score=("score", "mean"), solvable=("solvable", "first"))
        s, y = per["score"].to_numpy(), per["solvable"].to_numpy(bool)
        fpr, tpr = roc(s, y)
        a = summary[(summary["condition"] == cond) & (summary["n_count"] == "all")].iloc[0]
        row[2].plot(fpr, tpr, marker=".", label=f"AUROC {a['auroc']:.2f}")
        row[2].plot([0, 1], [0, 1], ls=":", color="gray")
        row[2].scatter([float((s[~y] > 2).mean())], [float((s[y] > 2).mean())], color="black", zorder=3,
                       label="cut: mean score > 2 -> solvable")
        row[2].set_xlabel("False positive rate (impossible called solvable)")
        row[2].set_ylabel("True positive rate")
        row[2].legend(fontsize=8, loc="lower right")
        row[0].set_title(f"{cond}: parsed {a['parse_rate']:.0%}, accuracy at cut {a['accuracy_at_cut']:.0%}, "
                         f"{y.sum()} solvable / {(~y).sum()} impossible problems", loc="left", fontsize=10)
    fig.suptitle("Countdown solvability judge (Qwen3-4B) vs exhaustive ground truth")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.results_dir / f"judge_scores.{ext}", dpi=300, bbox_inches="tight")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
