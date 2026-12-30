"""Qwen3-4B pass rate on Qwen3.6-27B-written easier variants of pass@128=0 MATH problems, per prompting style.

Reads <dir>/{gen_raw,synthetic_solved,eval}.jsonl from misc.math_easier. Writes
<dir>/summary.csv, relative.png (x = level / original level, all styles on one axis) and
by_level.png (x = raw level, one subplot per scale).

Usage:
    python -m visualize.math_easier --dir files/results/math_easier/qwen3.6-27b
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ORDER = ["single", "all9", "all4"]
LABELS = {"single": "one level per prompt (1–9)", "all9": "all levels in one prompt (1–9)",
          "all4": "all levels in one prompt (1–4)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=Path("files/results/math_easier/qwen3.6-27b"))
    args = ap.parse_args()

    raw = pd.read_json(args.dir / "gen_raw.jsonl", lines=True)
    solved = pd.read_json(args.dir / "synthetic_solved.jsonl", lines=True)
    df = pd.read_json(args.dir / "eval.jsonl", lines=True)
    df["pass rate (%)"] = 100 * df.n_ok / df.n_samples
    df["pass@128 > 0 (%)"] = 100 * (df.n_ok > 0)
    df["relative difficulty"] = df.level / df.orig_level
    df["style"] = df["style"].map(LABELS)

    print("parse rate per style:\n", raw.groupby("style").parse_ok.mean().round(3).to_string())
    summary = (df.groupby(["style", "level"])
               .agg(n=("n_ok", "size"), agree=("agree", "mean"), pass_rate=("pass rate (%)", "mean"),
                    pass128=("pass@128 > 0 (%)", "mean"), trunc=("n_trunc", "mean"))
               .round(2))
    summary["n_generated"] = solved.assign(style=solved["style"].map(LABELS)).groupby(["style", "level"]).size()
    summary.to_csv(args.dir / "summary.csv")
    print(summary.to_string())

    hue_order = [LABELS[s] for s in ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, y in zip(axes, ["pass rate (%)", "pass@128 > 0 (%)"]):
        sns.lineplot(df, x="relative difficulty", y=y, hue="style", hue_order=hue_order,
                     marker="o", errorbar=("ci", 95), ax=ax)
        ax.set(ylim=(0, 100), xlabel="requested level / original level (original = 1.0, pass@128 = 0)")
    axes[1].get_legend().remove()
    fig.suptitle("Qwen3-4B on Qwen3.6-27B easier variants (50 seeds, 128 samples, 95% CI)")
    fig.tight_layout()
    fig.savefig(args.dir / "relative.png", dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey="row")
    for col, (scale, styles) in enumerate([("1–9", ORDER[:2]), ("1–4", ORDER[2:])]):
        sub = df[df["style"].isin([LABELS[s] for s in styles])]
        for row, y in enumerate(["pass rate (%)", "pass@128 > 0 (%)"]):
            sns.lineplot(sub, x="level", y=y, hue="style", hue_order=[LABELS[s] for s in styles],
                         marker="o", errorbar=("ci", 95), ax=axes[row, col])
            axes[row, col].set(ylim=(0, 100), title=f"scale {scale} (original = {sub.orig_level.iloc[0]})"
                               if row == 0 else "")
    fig.tight_layout()
    fig.savefig(args.dir / "by_level.png", dpi=150)
    print(f"[viz] wrote {args.dir}/{{summary.csv,relative.png,by_level.png}}")


if __name__ == "__main__":
    main()
