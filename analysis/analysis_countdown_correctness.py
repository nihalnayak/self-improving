"""Check SGS Countdown problems and their supplied solutions.

Prints correctness and saves a bar plot to
files/results/sgs_correctness/countdown_correctness.png.

Run from the repo root:
    source env.sh

    # All current SGS Countdown runs in netscratch:
    "$PYTHON" -m analysis.analysis_countdown_correctness

    # Or run each difficulty configuration separately:
    PREFIX="$OUT_ROOT/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown"
    "$PYTHON" -m analysis.analysis_countdown_correctness --run "$PREFIX"-L10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_correctness --run "$PREFIX"-L1-10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_correctness --run "$PREFIX"-L1-3-10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_correctness --run "$PREFIX"-L1-3-5-10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_correctness --run "$PREFIX"-L1-3-5-7-10-150steps-*

Reads raw generations, including rejected ones. A correct generation has a
valid problem and a solution that uses every number once to reach the target.
An incorrect solution does not necessarily mean the puzzle is unsolvable.

Results observed on 2026-12-23 (all saved iterations):
    Configuration    Correct / generated    Correctness
    L10              No saved generations   --
    L1-10            No saved generations   --
    L1-3-10          16 / 678                2.4%
    L1-3-5-10        23 / 640                3.6%
    L1-3-5-7-10      19 / 780                2.4%

Generation counts differ because SGS conjectures once per unsolved target.
The base-Solver prefilter removes solved targets before iteration 1; further
targets become solved during training and stop receiving conjectures.
The runs share a Solver-step budget, not a fixed conjecture count.
"""

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sgs.tasks import Countdown, _countdown_correct


def correct_generation(text):
    _, problem = Countdown.conjecture(text)
    solutions = re.findall(r"<solution>(.*?)</solution>", text, re.DOTALL | re.IGNORECASE)
    return (problem is not None and bool(solutions)
            and _countdown_correct(solutions[-1].strip(), problem))


def print_result(label, correct, total):
    if total == 0:
        print(f"  {label}: no saved generations")
        return
    print(f"  {label}: {correct}/{total} correct ({correct / total:.1%}), "
          f"{total - correct} invalid or incorrect")


def plot_results(results, output):
    results.sort(key=lambda row: (row[0].count("-"), row[0]))
    labels = [label for label, correct, total in results]
    percentages = [100 * correct / total if total else float("nan")
                   for label, correct, total in results]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(labels)), percentages, color="#4477AA")
    for i, (label, correct, total) in enumerate(results):
        annotation = f"{percentages[i]:.1f}%\n({correct}/{total})" if total else "No data"
        ax.text(i, percentages[i] + 2 if total else 2, annotation,
                ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Correct question–answer pairs (%)")
    ax.set_xlabel("Training configuration")
    ax.set_title("Countdown SGS correctness (saved iterations)")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"\nSaved plot: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Check just this SGS run directory")
    parser.add_argument(
        "--runs-root", type=Path,
        default=Path(os.environ.get("OUT_ROOT", f"/n/netscratch/dam_lab/Lab/{os.environ['USER']}/sgs/runs")),
        help="Directory containing SGS runs (default: OUT_ROOT or netscratch)",
    )
    args = parser.parse_args()
    runs = [args.run] if args.run else sorted(args.runs_root.glob("sgs*-countdown-*"))
    if not runs:
        parser.error(f"No SGS Countdown runs found in {args.runs_root}")

    print("Checking problem validity and the supplied solution (including rejected generations).")
    results = []
    for run in runs:
        print(f"\n{run.name}")
        total, correct = 0, 0
        for path in sorted((run / "samples").glob("iter_*.json")):
            conjectures = json.loads(path.read_text())["conjectures"]
            n_correct = sum(correct_generation(c["completion"])
                            for c in conjectures)
            print_result(path.stem, n_correct, len(conjectures))
            total += len(conjectures)
            correct += n_correct
        print_result("Total", correct, total)
        match = re.search(r"-(L[\d-]+)-\d+(?:steps|iters)", run.name)
        label = match.group(1) if match else run.name
        results.append((label, correct, total))

    filename = f"countdown_{args.run.name}.png" if args.run else "countdown_correctness.png"
    plot_results(results, Path("files/results/sgs_correctness") / filename)


if __name__ == "__main__":
    main()

