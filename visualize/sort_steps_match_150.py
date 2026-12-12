"""Plot periodic and final validation accuracy from the 150-step sweep (sorting, lcm_wo_coprime, preorder)."""

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import pandas as pd

from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, METHODS, STEPS as STEP_METHODS, plt, user_content

CONFIGS = {"sorting": ("L128", "L8-128", "L8-16-128", "L8-16-32-128", "all", "step8"),
           "lcm_wo_coprime": ("L32", "L2-32", "L2-4-32", "L2-4-8-32", "L2-4-8-16-32"),
           "preorder": ("L128", "L8-128", "L8-16-128", "L8-16-32-128", "L8-16-32-64-128")}
# validation levels: 100 problems each (list length / operand digits / node count)
LEVELS = {"sorting": tuple(range(8, 129, 8)),
          "lcm_wo_coprime": tuple(range(2, 33, 2)),
          "preorder": tuple(range(8, 129, 8))}
# (title noun for train levels, x-axis noun for validation levels)
NOUNS = {"sorting": ("lengths", "list length"),
         "lcm_wo_coprime": ("digits", "operand digits"),
         "preorder": ("nodes", "node count")}
SERIES = {
    "grpo": METHODS["grpo"],
    "sgs-onpolicy-grpo-prefilter": STEP_METHODS["sgs-onpolicy-grpo-prefilter"],
    # authors' SGS (sgs.sgs_simple), Solver on correct rollouts with 0 < s <= 0.5 / s > 0
    "sgs-reinforce-half": ("SGS (REINFORCE½)", _TAB10[4]),
    "sgs-reinforce": ("SGS (REINFORCE)", _TAB10[9]),
    "base": ("Base", "gray"),
}
# Sorting only: GRPO on L128 with half the rows hinted (misc/make_hinted_sort_data.py); drawn in the L128 panel.
HINT_SERIES = {"L128-hint-step4": ("GRPO + hints (K step 4)", _TAB10[0]),
               "L128-hint-step8": ("GRPO + hints (K step 8)", _TAB10[2])}
STEPS = tuple(range(0, 151, 10))


def json_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def key(problem):
    """Hashable id of a problem (a sorting list, LCM operands, or preorder [inorder, postorder])."""
    return json.dumps(problem)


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


def periodic_scores(directory, method, task, train, val_task, val):
    """`val` maps key(problem) -> (problem, level); `val_task` builds the plain val prompts."""
    data = directory / "eval_samples"
    if method == "grpo":
        expected = {"train": {user_content(task, p): task.level(p) for p in train},
                    "val": {user_content(val_task, p): level for p, level in val.values()}}
    else:
        expected = {"train": {key(p): task.level(p) for p in train},
                    "val": {k: level for k, (_, level) in val.items()}}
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
                groups[split][key(row["list"])].append(row["correct"])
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
        target = key(row["list"])
        if target in groups:
            raise ValueError(f"Duplicate validation example in {samples}")
        groups[target] = row["correct"]
    return score_groups(groups, {k: level for k, (_, level) in val.items()}, 8)


def plot(results, scores, final, configs, variant, *, task, k, progress):
    fig, axes = plt.subplots(1, len(configs), figsize=(4 * len(configs), 4.5), sharex=True, sharey=True)
    x = "step" if progress else "length"
    ticks = range(0, 151, 30) if progress else LEVELS[task]
    train_noun, val_noun = NOUNS[task]
    for ax, config in zip(axes, configs):
        for method, (name, color) in SERIES.items():
            frame = final if method == "base" else scores
            cfg = "all" if method == "base" else config
            rows = frame[(frame["config"] == cfg) & (frame["method"] == method) & (frame["k"] == k)]
            if rows.empty:   # sorting-only series on lcm / preorder
                continue
            if progress and method == "base":
                ax.axhline(rows.loc[rows["length"] == "all", "pass"].item(), ls=":", color=color, label=name)
            else:
                lengths = rows["length"]
                rows = rows[lengths.eq("all") if progress else lengths.ne("all")].sort_values(x)
                ax.plot(rows[x], rows["pass"], marker="o", markersize=4, lw=2, color=color, label=name,
                        ls=":" if method == "base" else "-")
        for hint_config, (name, color) in HINT_SERIES.items() if task == "sorting" and config == "L128" else ():
            rows = scores[(scores["config"] == hint_config) & (scores["method"] == "grpo") & (scores["k"] == k)]
            lengths = rows["length"]
            rows = rows[lengths.eq("all") if progress else lengths.ne("all")].sort_values(x)
            ax.plot(rows[x], rows["pass"], marker="o", markersize=4, lw=2, color=color, label=name)
        lengths = {"all": "8, 16, 32, 64, 128", "step8": "8, 16, …, 128"}
        title = lengths.get(config, config.removeprefix("L").replace("-", ", "))
        ax.set_title(f"Train {train_noun}: {title}")
        ax.set_xlabel("Solver optimizer step" if progress else f"Validation {val_noun}")
        ax.set_xticks(ticks)
        if not progress:
            ax.tick_params(axis="x", labelrotation=45)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"Validation pass@{k}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    stem = f"validation_{'progress' if progress else 'final'}_pass{k}" + (f"_{variant}" if variant else "")
    for ext in ("png", "pdf"):
        fig.savefig(results / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(CONFIGS), default="sorting")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    results = args.results_dir
    val_task = TASKS[args.task]
    val = {key(p): (p, val_task.level(p)) for p in val_task.load(str(args.validation))}
    if Counter(level for _, level in val.values()) != {level: 100 for level in LEVELS[args.task]}:
        raise ValueError(f"Expected 100 distinct validation examples at each level in {LEVELS[args.task]}")

    configs = CONFIGS[args.task]
    periodic, final = [], []
    methods = ["grpo", "sgs-onpolicy-grpo-prefilter"]
    if args.task == "sorting":
        methods += ["sgs-reinforce-half", "sgs-reinforce"]
    runs = [(config, method) for config in configs for method in methods]
    if args.task == "sorting":
        runs += [(config, "grpo") for config in HINT_SERIES]
    for config, method in runs:
        directory = results / f"{method}-{config}"
        run_args = json.loads((directory / "periodic" / "args.json").read_text())
        task = TASKS[run_args.get("task", "sorting")]
        train = task.load(run_args["dataset"])
        if len({key(p) for p in train}) != 1000:
            raise ValueError(f"Expected 1,000 distinct training examples for {directory}")
        periodic += [{"config": config, "method": method, **row}
                     for row in periodic_scores(directory / "periodic", method, task, train, val_task, val)]
        final += [{"config": config, "method": method, **row}
                  for row in final_scores(directory / "final", val)]
    final += [{"config": "all", "method": "base", **row} for row in final_scores(results / "base" / "final", val)]
    periodic_df, final_df = pd.DataFrame(periodic), pd.DataFrame(final)
    periodic_df.to_csv(results / "periodic_scores.csv", index=False)
    final_df.to_csv(results / "final_validation_scores.csv", index=False)
    overall_val = periodic_df[(periodic_df["split"] == "val") & (periodic_df["length"] == "all")]
    variants = (("with_step8", configs), ("without_step8", configs[:-1])) if args.task == "sorting" else ((None, configs),)
    for variant, panel_configs in variants:
        plot(results, overall_val, final_df, panel_configs, variant, task=args.task, k=1, progress=True)
        for k in (1, 5, 8):
            plot(results, final_df, final_df, panel_configs, variant, task=args.task, k=k, progress=False)


if __name__ == "__main__":
    main()
