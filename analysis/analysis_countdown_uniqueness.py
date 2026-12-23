"""Count unique SGS Countdown problems, answers, and question+answer pairs.

Prints counts and saves a grouped bar plot to
files/results/sgs_uniqueness/countdown_uniqueness.png.

Run from the repo root:
    source env.sh
    "$PYTHON" -m analysis.analysis_countdown_uniqueness

    # Or run each configuration separately:
    PREFIX="$OUT_ROOT/sgs-onpolicy-grpo-prefilter-qwen3-4b-countdown"
    "$PYTHON" -m analysis.analysis_countdown_uniqueness --run "$PREFIX"-L10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_uniqueness --run "$PREFIX"-L1-10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_uniqueness --run "$PREFIX"-L1-3-10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_uniqueness --run "$PREFIX"-L1-3-5-10-150steps-*
    "$PYTHON" -m analysis.analysis_countdown_uniqueness --run "$PREFIX"-L1-3-5-7-10-150steps-*

Counts pool all saved iterations within each run, using raw generations even
when the supplied answer is incorrect. Only complete, parseable pairs count;
malformed or incomplete generations are skipped and reported.
Plot labels show the total parsed problems/answers for each configuration
(one problem and one answer per parsed pair, including duplicates).
Problems match when their sorted numbers (including duplicates) and targets
match; level labels are ignored. Answers match as text after trimming outer
whitespace; equivalent expressions with different text remain distinct.

Results observed on 2026-12-23 (all saved iterations):
    Config          Generated  Parsed  Skipped  Problems  Answers  Pairs
    L10                     0       0        0         0        0      0
    L1-10                   0       0        0         0        0      0
    L1-3-10               678     678        0        86      103    155
    L1-3-5-10             640     640        0        93      114    165
    L1-3-5-7-10           780     780        0        96      115    168

Problems, Answers, and Pairs are unique counts among the parsed pairs.
Zero generated means no saved generations. Results can change as more
iterations are saved.
"""

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def parse_pair(text):
    problems = re.findall(r"<problem>(.*?)</problem>", text, re.DOTALL | re.IGNORECASE)
    answers = re.findall(r"<solution>(.*?)</solution>", text, re.DOTALL | re.IGNORECASE)
    if not problems or not answers or not answers[-1].strip():
        return None
    try:
        problem = json.loads(problems[-1])
        numbers, target = problem["numbers"], problem["target"]
        if not isinstance(numbers, list) or any(type(n) is not int for n in numbers) \
                or type(target) is not int:
            return None
        question = (tuple(sorted(numbers)), target)
        return question, answers[-1].strip()
    except (ValueError, TypeError, KeyError):
        return None


def analyze_run(run):
    questions, answers, pairs = set(), set(), set()
    total = skipped = 0
    for path in sorted((run / "samples").glob("iter_*.json")):
        for generation in json.loads(path.read_text())["conjectures"]:
            total += 1
            pair = parse_pair(generation["completion"])
            if pair is None:
                skipped += 1
                continue
            question, answer = pair
            questions.add(question)
            answers.add(answer)
            pairs.add(pair)
    return {"Generated": total, "Parsed pairs": total - skipped, "Skipped": skipped,
            "Unique problems": len(questions), "Unique answers": len(answers),
            "Unique question+answer pairs": len(pairs)}


def plot_results(results, output):
    results.sort(key=lambda row: (row[0].count("-"), row[0]))
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["Unique problems", "Unique answers", "Unique question+answer pairs"]
    colors = ["#4477AA", "#EEAA33", "#228833"]
    width = 0.25
    for j, (metric, color) in enumerate(zip(metrics, colors)):
        positions = [i + (j - 1) * width for i in range(len(results))]
        values = [counts[metric] if counts["Generated"] else float("nan")
                  for label, counts in results]
        bars = ax.bar(positions, values, width, label=metric, color=color)
        annotations = [str(counts[metric]) if counts["Generated"] else ""
                       for label, counts in results]
        ax.bar_label(bars, labels=annotations, padding=3, fontsize=9)
    for i, (label, counts) in enumerate(results):
        if not counts["Generated"]:
            ax.text(i, 0.02, "No data", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom")
    labels = [f"{label}\nTotal: {counts['Parsed pairs']}" for label, counts in results]
    ax.set_xticks(range(len(results)), labels)
    ax.set_xlim(-0.5, len(results) - 0.5)
    maximum = max(counts[metric] for label, counts in results for metric in metrics)
    ax.set_ylim(0, max(1, maximum * 1.3))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Unique count")
    ax.set_xlabel("Training configuration (total parsed problems/answers)")
    ax.set_title("Countdown SGS uniqueness (saved iterations)")
    ax.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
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
    results = []
    for run in runs:
        print(f"\n{run.name}")
        counts = analyze_run(run)
        for label, count in counts.items():
            print(f"  {label}: {count}")
        match = re.search(r"-(L[\d-]+)-\d+(?:steps|iters)", run.name)
        label = match.group(1) if match else run.name
        results.append((label, counts))

    filename = f"countdown_{args.run.name}.png" if args.run else "countdown_uniqueness.png"
    plot_results(results, Path("files/results/sgs_uniqueness") / filename)


if __name__ == "__main__":
    main()
