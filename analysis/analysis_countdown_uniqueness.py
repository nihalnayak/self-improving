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

Counts pool all saved iterations within each run. Two sections report valid
puzzles only and all puzzles (valid and invalid). Validity uses the training
task's question validator; supplied answers need not be correct in either
section. Only complete, parseable question+answer pairs can be counted.
Each section shows total generations, counted pairs and excluded generations.
Problems match when their sorted numbers (including duplicates) and targets
match; level labels are ignored.
Answers match as text after trimming outer whitespace, so differently written
solutions remain distinct. Counts deduplicate within each run, not across runs.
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

from sgs.tasks import Countdown


def parse_pair(text):
    problems = [p.strip() for p in re.findall(
        r"<problem>(.*?)</problem>", text, re.DOTALL | re.IGNORECASE) if p.strip()]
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
    sections = {"Valid puzzles": [], "All puzzles (valid and invalid)": []}
    total = 0
    for path in sorted((run / "samples").glob("iter_*.json")):
        for generation in json.loads(path.read_text())["conjectures"]:
            total += 1
            text = generation["completion"]
            pair = parse_pair(text)
            if pair is None:
                continue
            sections["All puzzles (valid and invalid)"].append(pair)
            if Countdown.conjecture(text)[1] is not None:
                sections["Valid puzzles"].append(pair)
    return {
        section: {"Generated": total, "Counted pairs": len(pairs),
                  "Excluded": total - len(pairs),
                  "Unique problems": len({question for question, answer in pairs}),
                  "Unique answers": len({answer for question, answer in pairs}),
                  "Unique question+answer pairs": len(set(pairs))}
        for section, pairs in sections.items()
    }


def plot_results(results, output):
    results.sort(key=lambda row: (row[0].count("-"), row[0]))
    fig, axes = plt.subplots(2, 1, figsize=(11, 10))
    metrics = ["Unique problems", "Unique answers", "Unique question+answer pairs"]
    colors = ["#4477AA", "#EEAA33", "#228833"]
    width = 0.25
    for ax, section in zip(axes, ("Valid puzzles", "All puzzles (valid and invalid)")):
        section_results = [(label, counts[section]) for label, counts in results]
        for j, (metric, color) in enumerate(zip(metrics, colors)):
            positions = [i + (j - 1) * width for i in range(len(results))]
            values = [counts[metric] if counts["Counted pairs"] else float("nan")
                      for label, counts in section_results]
            bars = ax.bar(positions, values, width, label=metric, color=color)
            annotations = [str(counts[metric]) if counts["Counted pairs"] else ""
                           for label, counts in section_results]
            ax.bar_label(bars, labels=annotations, padding=3, fontsize=9)
        for i, (label, counts) in enumerate(section_results):
            if not counts["Counted pairs"]:
                ax.text(i, 0.02, "No counted pairs", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom")
        labels = [f"{label}\nGenerated: {counts['Generated']}\n"
                  f"Counted: {counts['Counted pairs']}\nExcluded: {counts['Excluded']}"
                  for label, counts in section_results]
        ax.set_xticks(range(len(results)), labels)
        ax.set_xlim(-0.5, len(results) - 0.5)
        maximum = max(counts[metric] for label, counts in section_results for metric in metrics)
        ax.set_ylim(0, max(1, maximum * 1.3))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Unique count")
        ax.set_xlabel("Training configuration")
        ax.set_title(section)
        ax.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Countdown SGS uniqueness (saved iterations)")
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
        for section, section_counts in counts.items():
            print(f"  {section}:")
            for label, count in section_counts.items():
                print(f"    {label}: {count}")
        match = re.search(r"-(L[\d-]+)-\d+(?:steps|iters)", run.name)
        label = match.group(1) if match else run.name
        results.append((label, counts))

    filename = f"countdown_{args.run.name}.png" if args.run else "countdown_uniqueness.png"
    plot_results(results, Path("files/results/sgs_uniqueness") / filename)


if __name__ == "__main__":
    main()
