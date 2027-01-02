"""Plot validation pass@k over optimizer steps for GRPO and SGS Simple runs."""

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def pass_at_k(flags, k):
    n = len(flags)
    if n < k:
        raise ValueError(f"Need at least {k} validation samples per problem; found {n}")
    misses = n - sum(flags)
    return 1 - comb(misses, k) / comb(n, k)


def score_file(path, *, metric, method):
    groups = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if method == "sgs":
                if row.get("split") != "val":
                    continue
                problem = json.dumps(row["list"], sort_keys=True)
                correct = row["correct"]
            else:
                problem = row["gts"]
                correct = row["acc"]
            groups[problem].append(bool(correct))
    if not groups:
        raise ValueError(f"No validation samples found in {path}")
    return sum(pass_at_k(flags, metric) for flags in groups.values()) / len(groups)


def grpo_scores(run_dir, metric):
    paths = sorted((run_dir / "eval_samples" / "val").glob("*.jsonl"),
                   key=lambda path: int(path.stem))
    return [(int(path.stem), score_file(path, metric=metric, method="grpo")) for path in paths]


def sgs_scores(run_dir, metric):
    paths = sorted((run_dir / "eval_samples").glob("step_*.jsonl"),
                   key=lambda path: int(path.stem.removeprefix("step_")))
    return [(int(path.stem.removeprefix("step_")), score_file(path, metric=metric, method="sgs"))
            for path in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grpo-run", type=Path, required=True,
                        help="GRPO run directory containing eval_samples/val/*.jsonl")
    parser.add_argument("--sgs-run", type=Path, required=True,
                        help="SGS Simple run directory containing eval_samples/step_*.jsonl")
    parser.add_argument("--metric", type=int, choices=(1, 5, 8), default=8,
                        help="Validation pass@k to plot (default: 8)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output image path (default: matching task results directory)")
    args = parser.parse_args()

    grpo = grpo_scores(args.grpo_run, args.metric)
    sgs = sgs_scores(args.sgs_run, args.metric)
    if not grpo or not sgs:
        raise ValueError("Both run directories need at least one saved validation evaluation")

    run_names = f"{args.grpo_run} {args.sgs_run}".lower()
    tasks = [task for task in ("countdown", "sokoban") if task in run_names]
    if len(tasks) != 1:
        raise ValueError("Could not determine one task from the run paths; pass --output explicitly")
    output = args.output or Path(
        f"files/results/grpo_vs_sgs_simple_{tasks[0]}/pass{args.metric}_vs_steps.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, scores, color in (("GRPO", grpo, "#1f77b4"), ("SGS Simple", sgs, "#ff7f0e")):
        steps, values = zip(*scores)
        ax.plot(steps, values, marker="o", markersize=4, linewidth=2,
                label=label, color=color)
    ax.set(xlabel="Solver optimizer steps", ylabel=f"Validation pass@{args.metric}",
           ylim=(0, 1), title=f"GRPO vs SGS Simple: validation pass@{args.metric}")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
