"""Check SGS Sokoban problems and their supplied move sequences.

Prints correctness and saves a bar plot to
files/results/sgs_correctness/sokoban_correctness.png.

Run from the repo root:
    source env.sh

    # All current SGS Sokoban runs in netscratch:
    "$PYTHON" -m analysis.analysis_sokoban_correctness

    # Or run each difficulty configuration separately:
    PREFIX="$OUT_ROOT/sgs-onpolicy-grpo-prefilter-qwen3-4b-sokoban"
    "$PYTHON" -m analysis.analysis_sokoban_correctness --run "$PREFIX"-L7-150steps-*
    "$PYTHON" -m analysis.analysis_sokoban_correctness --run "$PREFIX"-L1-7-150steps-*
    "$PYTHON" -m analysis.analysis_sokoban_correctness --run "$PREFIX"-L1-2-7-150steps-*
    "$PYTHON" -m analysis.analysis_sokoban_correctness --run "$PREFIX"-L1-2-4-7-150steps-*
    "$PYTHON" -m analysis.analysis_sokoban_correctness --run "$PREFIX"-L1-2-4-6-7-150steps-*

Reads raw generations, including rejected ones. Checks board validity and
the supplied solution separately from SGS question acceptance. The
board must be rectangular, enclosed by walls, at most 10x10, and have one
player and 1-6 boxes with equally many goals. It must start unsolved. The
supplied UDLR sequence must contain at most 80 moves and leave
every box on a goal when replayed. Blocked moves do nothing, as in training.
An incorrect sequence does not necessarily mean the puzzle is unsolvable.

Results observed on 2026-12-23 (all saved iterations, including rejected attempts):
    Configuration    Correct / generated    Correctness
    L7               2908 / 2995             97.1%
    L1-7             1686 / 1763             95.6%
    L1-2-7           1616 / 1714             94.3%
    L1-2-4-7         768 / 877               87.6%
    L1-2-4-6-7       811 / 914               88.7%

These are snapshots of saved iterations; some runs are still in progress.
"""

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sgs.tasks import Sokoban, _sokoban_correct


def correct_generation(text):
    _, problem = Sokoban.conjecture(text)
    solutions = re.findall(r"<solution>(.*?)</solution>", text, re.DOTALL | re.IGNORECASE)
    if problem is None or not solutions:
        return False
    moves = solutions[-1].strip()
    return (bool(re.fullmatch(r"[UDLR]{1,80}", moves))
            and _sokoban_correct(moves, problem["board"]))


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
    ax.bar(range(len(labels)), percentages, color="#228833")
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
    ax.set_title("Sokoban SGS correctness (saved iterations)")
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
    runs = [args.run] if args.run else sorted(args.runs_root.glob("sgs*-sokoban-*"))
    if not runs:
        parser.error(f"No SGS Sokoban runs found in {args.runs_root}")

    print("Checking board validity and the supplied moves (including rejected generations).")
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

    filename = f"sokoban_{args.run.name}.png" if args.run else "sokoban_correctness.png"
    plot_results(results, Path("files/results/sgs_correctness") / filename)


if __name__ == "__main__":
    main()
