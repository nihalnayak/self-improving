"""Qwen3-4B-written k-letter figlet tasks: how often its drawing matches pyfiglet, zero-shot vs. icl.

Reads <dir>/conjectures.jsonl from misc.figlet_easier. Writes <dir>/success_by_k.png.

Usage:
    python -m visualize.figlet_easier --dir files/results/figlet_easier/qwen3-4b
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=Path("files/results/figlet_easier/qwen3-4b"))
    args = ap.parse_args()

    df = pd.read_json(args.dir / "conjectures.jsonl", lines=True)
    df["figlet matches word (%)"] = 100 * df["match"]
    df["similarity to pyfiglet"] = df["similarity"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, y in zip(axes, ["figlet matches word (%)", "similarity to pyfiglet"]):
        sns.lineplot(df, x="k", y=y, hue="variant", hue_order=["zero-shot", "icl"], marker="o",
                     errorbar=("ci", 95), ax=ax)
        ax.set(xlabel="letters in requested word (k)", xticks=range(1, 10),
               ylim=(0, 100) if y.endswith("(%)") else (0, 1))
    axes[1].get_legend().remove()
    fig.suptitle("Qwen3-4B k-letter figlet tasks from 10-letter seeds (exact match vs. pyfiglet, 95% CI)")
    fig.tight_layout()
    fig.savefig(args.dir / "success_by_k.png", dpi=150)
    print(f"[saved] {args.dir}/success_by_k.png")


if __name__ == "__main__":
    main()
