"""Plot sorting list lengths from training datasets or an SGS run.

By default, each panel stacks the first 1000 rows (original) and the remaining
rows (synthetic) of a training file for lengths 1–128. With --synthetic-jsonl,
each panel shows one generation iteration, with an overflow bin for lengths >128.

Usage:
    python -m analysis.synth_length_hist
    python -m analysis.synth_length_hist --synthetic-jsonl /path/to/synthetic.jsonl
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

MAX_LEN = 128
N_ORIG = 1000  # rows [:N_ORIG] are the original split, the rest are synthetic
# file stem -> train lengths, in plot order (sorting_1000 is sort_curves.py's "all" config)
TRAIN_LENGTHS = {"sorting_1000_L8-128": "8, 128", "sorting_1000_L8-16-128": "8, 16, 128",
                 "sorting_1000_L8-16-32-128": "8, 16, 32, 128", "sorting_1000": "8, 16, 32, 64, 128"}


def plot_synthetic_iterations(path):
    by_iteration = defaultdict(Counter)
    overflow = MAX_LEN + 1
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            by_iteration[row["iter"]][min(len(row["synthetic"]), overflow)] += 1
    if not by_iteration:
        raise ValueError(f"No synthetic samples in {path}")

    lengths = range(1, overflow + 1)
    overflow_x = MAX_LEN + 20  # Separate the overflow category from numeric lengths.
    positions = [*range(1, MAX_LEN + 1), overflow_x]
    ticks = list(range(16, MAX_LEN + 1, 16))
    tick_labels = [str(tick) for tick in ticks] + [f">{MAX_LEN}"]
    n_iters = len(by_iteration)
    fig, axes = plt.subplots(1, n_iters, figsize=(5 * n_iters, 4),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (iteration, counts) in zip(axes[0], sorted(by_iteration.items())):
        ax.bar(positions, [counts[length] for length in lengths], width=1.0, color="C0")
        ax.set_title(f"SGS iteration {iteration} ({sum(counts.values()):,} samples)")
        ax.set_xticks([*ticks, overflow_x], tick_labels)
        ax.set_xlim(0.5, overflow_x + 5)
        ax.set_xlabel("List length")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Count (log scale)")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("files/data/sorting_sgs_onpolicy_5iters_synth"))
    ap.add_argument("--synthetic-jsonl", type=Path, help="SGS synthetic samples grouped by iteration")
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/analysis/synth_length_hist"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    if args.synthetic_jsonl is not None:
        fig = plot_synthetic_iterations(args.synthetic_jsonl)
        for ext in ("pdf", "png"):
            fig.savefig(args.out_dir / f"synth_length_hist_v2.{ext}", dpi=300, bbox_inches="tight")
        return

    files = [args.data_dir / f"{n}.jsonl" for n in TRAIN_LENGTHS]
    edges = np.arange(1, MAX_LEN + 2)
    xs = edges[:-1]
    fig, axes = plt.subplots(1, len(files), figsize=(5 * len(files), 4), sharey=True)
    for ax, f in zip(axes, files):
        lens = np.array([len(json.loads(line)["list"]) for line in open(f)])
        orig, synth = lens[:N_ORIG], lens[N_ORIG:]
        n_kept = (lens <= MAX_LEN).sum()
        orig_counts, _ = np.histogram(orig, bins=edges)
        synth_counts, _ = np.histogram(synth, bins=edges)
        ax.bar(xs, orig_counts, width=1.0, color="tab:red", label="original")
        ax.bar(xs, synth_counts, width=1.0, bottom=orig_counts, color="C0", label="synthetic")
        ax.set_title(f"Train Lengths\n{TRAIN_LENGTHS[f.stem]}\n{n_kept}/{len(lens)} shown ({len(lens) - n_kept} outliers removed)",
                     fontsize=10)
        ax.set_xlim(0.5, MAX_LEN + 0.5)
        ax.set_xticks(range(8, MAX_LEN + 1, 8))
        ax.set_xlabel("list length")
        ax.tick_params(axis="x", rotation=60)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("count (log)")
    axes[0].legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"synth_length_hist.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
