"""Plot periodic and final sorting accuracy from the 150-step sweep."""

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import pandas as pd

from sgs.tasks import Sorting
from visualize.sort_curves import METHODS, STEPS as STEP_METHODS, plt, user_content

CONFIGS = ("L128", "L8-128", "L8-16-128", "L8-16-32-128", "all", "step8")
SERIES = {
    "grpo": METHODS["grpo"],
    "sgs-onpolicy-grpo-prefilter": STEP_METHODS["sgs-onpolicy-grpo-prefilter"],
    "base": ("Base", "gray"),
}
LENGTHS = tuple(range(8, 129, 8))
STEPS = tuple(range(0, 151, 10))


def json_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def score_groups(groups, targets, n):
    """Average each target's pass@k estimate over sampled subsets of size k."""
    if groups.keys() != targets.keys() or any(len(flags) != n for flags in groups.values()):
        raise ValueError(f"Expected {len(targets)} targets with {n} generations each")
    metrics = defaultdict(list)
    for target, flags in groups.items():
        misses = n - sum(flags)
        for k in (1, 5, 8) if n == 8 else (1,):
            score = 1 - comb(misses, k) / comb(n, k)
            metrics[k, targets[target]].append(score)
            metrics[k, "all"].append(score)
    return [{"k": k, "length": length, "count": len(scores), "pass": sum(scores) / len(scores)}
            for (k, length), scores in metrics.items()]


def periodic_scores(directory, method, train, val):
    data = directory / "eval_samples"
    if method == "grpo":
        expected = {split: {user_content(Sorting, list(xs)): len(xs) for xs in targets}
                    for split, targets in (("train", train), ("val", val))}
    else:
        expected = {"train": {tuple(xs): len(xs) for xs in train}, "val": val}
    for step in STEPS:
        groups = {"train": defaultdict(list), "val": defaultdict(list)}
        val_n = 8
        if method == "grpo":
            filename = f"{step}.jsonl"
            if (data / "val" / filename).is_file():
                sources = ((split, data / split / filename) for split in groups)
            else:
                sources = ((None, data / filename),)
                val_n = 1
            for split, path in sources:
                for row in json_rows(path):
                    prompt = row["input"].removeprefix("user\n").split("\nassistant\n")[0]
                    target_split = split or ("val" if prompt in expected["val"] else "train")
                    groups[target_split][prompt].append(row["acc"] > 0.5)
        else:
            for row in json_rows(data / f"step_{step:04d}.jsonl"):
                split = {"eval": "train", "val": "val"}[row["split"]]
                groups[split][tuple(row["list"])].append(row["correct"])
        for split, n in (("train", 1), ("val", val_n)):
            try:
                scores = score_groups(groups[split], expected[split], n)
            except ValueError as exc:
                raise ValueError(f"{directory}: step {step}, {split}: {exc}") from exc
            yield from ({"step": step, "split": split, **row} for row in scores)


def final_scores(directory, val):
    samples, = directory.glob("**/val_samples.jsonl")
    groups = {}
    for row in json_rows(samples):
        target = tuple(row["list"])
        if target in groups:
            raise ValueError(f"Duplicate validation example in {samples}")
        groups[target] = row["correct"]
    return score_groups(groups, val, 8)


def plot(results, scores, final, configs, variant, *, k, progress):
    fig, axes = plt.subplots(1, len(configs), figsize=(4 * len(configs), 4.5), sharex=True, sharey=True)
    x = "step" if progress else "length"
    ticks = range(0, 151, 30) if progress else LENGTHS
    for ax, config in zip(axes, configs):
        for method, (name, color) in SERIES.items():
            frame = final if method == "base" else scores
            cfg = "all" if method == "base" else config
            rows = frame[(frame["config"] == cfg) & (frame["method"] == method) & (frame["k"] == k)]
            if progress and method == "base":
                ax.axhline(rows.loc[rows["length"] == "all", "pass"].item(), ls=":", color=color, label=name)
            else:
                lengths = rows["length"]
                rows = rows[lengths.eq("all") if progress else lengths.ne("all")].sort_values(x)
                ax.plot(rows[x], rows["pass"], marker="o", markersize=4, lw=2, color=color, label=name,
                        ls=":" if method == "base" else "-")
        lengths = {"all": "8, 16, 32, 64, 128", "step8": "8, 16, …, 128"}
        title = lengths.get(config, config.removeprefix("L").replace("-", ", "))
        ax.set_title(f"Train lengths: {title}")
        ax.set_xlabel("Solver optimizer step" if progress else "Validation list length")
        ax.set_xticks(ticks)
        if not progress:
            ax.tick_params(axis="x", labelrotation=45)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"Validation pass@{k}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    stem = f"validation_{'progress' if progress else 'final'}_pass{k}_{variant}"
    for ext in ("png", "pdf"):
        fig.savefig(results / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    results = args.results_dir
    val = {tuple(row["list"]): len(row["list"]) for row in json_rows(args.validation)}
    if Counter(val.values()) != {length: 100 for length in LENGTHS}:
        raise ValueError("Expected 100 distinct validation examples at each length from 8 to 128")

    periodic, final = [], []
    for config in CONFIGS:
        for method in ("grpo", "sgs-onpolicy-grpo-prefilter"):
            directory = results / f"{method}-{config}"
            run_args = json.loads((directory / "periodic" / "args.json").read_text())
            train = [row["list"] for row in json_rows(Path(run_args["dataset"]))]
            if len({tuple(xs) for xs in train}) != 1000:
                raise ValueError(f"Expected 1,000 distinct training examples for {directory}")
            periodic += [{"config": config, "method": method, **row}
                         for row in periodic_scores(directory / "periodic", method, train, val)]
            final += [{"config": config, "method": method, **row}
                      for row in final_scores(directory / "final", val)]
    final += [{"config": "all", "method": "base", **row} for row in final_scores(results / "base" / "final", val)]
    periodic_df, final_df = pd.DataFrame(periodic), pd.DataFrame(final)
    periodic_df.to_csv(results / "periodic_scores.csv", index=False)
    final_df.to_csv(results / "final_validation_scores.csv", index=False)
    overall_val = periodic_df[(periodic_df["split"] == "val") & (periodic_df["length"] == "all")]
    for variant, configs in (("with_step8", CONFIGS), ("without_step8", CONFIGS[:-1])):
        plot(results, overall_val, final_df, configs, variant, k=1, progress=True)
        for k in (1, 5, 8):
            plot(results, final_df, final_df, configs, variant, k=k, progress=False)


if __name__ == "__main__":
    main()
