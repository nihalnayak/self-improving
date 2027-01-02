"""Plot the fraction of synthetic Countdown problems solvable at each iteration."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


def can_make_target(numbers, target):
    """Can we reach target using every number exactly once?"""
    if len(numbers) == 1:
        return numbers[0] == target

    # Pick two numbers, combine them, and see if the smaller problem works.
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            left, right = numbers[i], numbers[j]
            rest = [n for k, n in enumerate(numbers) if k != i and k != j]

            results = [left + right, left - right, right - left, left * right]
            if right != 0:
                results.append(left / right)
            if left != 0:
                results.append(right / left)

            for result in results:
                if can_make_target(rest + [result], target):
                    return True

    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic_jsonl", type=Path, help="SGS Simple synthetic.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("files/results/sgs_simple_countdown_solvability.png"),
        help="Where to save the plot",
    )
    args = parser.parse_args()

    # For each iteration, store [number of solvable problems, total problems].
    counts = defaultdict(lambda: [0, 0])
    with args.synthetic_jsonl.open() as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            problem = row["synthetic"]
            numbers = [Fraction(n) for n in problem["numbers"]]
            target = Fraction(problem["target"])

            counts[row["iter"]][0] += can_make_target(numbers, target)
            counts[row["iter"]][1] += 1

    if not counts:
        raise ValueError(f"No synthetic problems found in {args.synthetic_jsonl}")

    iterations = sorted(counts)
    rates = [counts[i][0] / counts[i][1] for i in iterations]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iterations, rates, marker="o", markersize=4, linewidth=2)
    ax.set(
        xlabel="SGS Simple iteration",
        ylabel="Solvable synthetic tasks",
        ylim=(0, 1),
        title="Countdown synthetic task solvability",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)

    print(f"Wrote {args.output}")
    print("Iteration  Solvable / Total  Rate")
    for iteration in iterations:
        solvable, total = counts[iteration]
        print(f"{iteration:9d}  {solvable:9d} / {total:<5d}  {solvable / total:.1%}")


if __name__ == "__main__":
    main()
