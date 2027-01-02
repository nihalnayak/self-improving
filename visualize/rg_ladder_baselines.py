"""Sorting + RG curriculum tasks, hard-only training: GRPO vs SGS (REINFORCE½) vs SSP (REINFORCE½, epoch / eager),
step-matched (50 Solver steps) and FLOPs-matched.

Per run, periodic val pass@k (n = 8 samples) from eval_samples/, and cumulative training FLOPs
(sgs.common.train_flops; eval excluded) at each eval: hand-rolled runs log `flops` in eval_pass*.jsonl;
GRPO (verl) is rebuilt from verl_metrics.jsonl: per step, T = perf/total_num_tokens over 1 + old log-prob
+ reference forward passes (when timed) and one training pass.

Budget B per task = the largest FLOPs any self-play method used to reach step 50 (stage 1). A method's
FLOPs-matched point is its last eval with FLOPs <= B, from its stage-2 run (--max-flops B) if there is
one, else from its 50-step run.

Writes, into --results-dir:
    rg_ladder_pass{1,5,8}.{pdf,png}   rows = tasks; cols = (1) val pass@k vs level, step 50 (solid) and
                                      FLOPs-matched (dashed); (2) val pass@k vs step; (3) val pass@k vs
                                      FLOPs, B dotted; (4) hardest-level pass@k vs FLOPs;
                                      gray = base model (step-0 evals averaged over runs)
    rg_ladder_pass1_{by_level,vs_step}.{pdf,png}
                                      columns 1 / 2 of the pass@1 figure alone, one panel per task,
                                      y-axis autoscaled
    scores.csv                        every (task, method, stage, step, flops, level, k, pass)
    budget.csv                        per task: B, each method's FLOPs at step 50, GRPO FLOPs per step
--budget-only writes budget.csv from the stage-1 runs and stops (run_stage2_flops.sh reads it).
--stage steps<N> (default steps50) picks the step-matched stage; other than steps50, only that stage is read
(no FLOPs stage) and every output above gets the prefix steps<N>_ (e.g. rg_ladder_steps200_pass1.png).

Layout: <results-dir>/{steps50,flops}/<task>/<method>/ with args.json, eval_pass*.jsonl,
eval_samples/ (and verl_metrics.jsonl for GRPO), copied there by the train sbatch.

Usage:
    python -m visualize.rg_ladder_baselines --results-dir files/results/rg_ladder/qwen3-4b
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sgs.common import model_params, train_flops
from sgs.tasks import TASKS
from visualize.sort_curves import _TAB10, plt
from visualize.sort_steps_match_150 import key, periodic_scores

TASK_NAMES = {"sorting": "Sorting", "rg_countdown": "Countdown", "dice": "Dice", "rg_lcm": "LCM"}
# method -> (legend name, color, marker); fixed order, secondary encoding by marker
METHODS = {"grpo": ("GRPO", "black", "o"),
           "sgs": ("SGS (REINFORCE½)", _TAB10[4], "s"),
           "ssp": ("SSP (REINFORCE½)", _TAB10[1], "^"),
           "ssp-eager": ("SSP eager (REINFORCE½)", _TAB10[2], "D")}
SELF_PLAY = ("sgs", "ssp", "ssp-eager")
STAGE, STEP = "steps50", 50   # step-matched stage and its last Solver step; set by --stage
HARDEST = {"sorting": 128, "rg_countdown": 4, "dice": 4, "rg_lcm": 4}   # val level of the train set (RG level 3; sorting L128)


def jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def eval_points(run, method, n_params):
    """[(step, flops)] of the run's periodic evals."""
    if method != "grpo":
        (path,) = run.glob("eval_pass*.jsonl")
        return [(r["step"], r["flops"]) for r in jsonl(path) if "step" in r]
    cum, flops = 0.0, {0: 0.0}
    for r in sorted(jsonl(run / "verl_metrics.jsonl"), key=lambda r: r["step"]):
        d = r["data"]
        if "perf/total_num_tokens" not in d:
            continue
        T = d["perf/total_num_tokens"]
        passes = 1 + ("timing_s/old_log_prob" in d) + any(k.startswith("timing_s/") and "ref" in k.lower() for k in d)
        cum += train_flops(n_params, passes * T, T)
        flops[r["step"]] = cum
    steps = sorted(int(p.stem) for p in (run / "eval_samples" / "val").glob("*.jsonl"))
    return [(s, flops[s]) for s in steps if s in flops]


def run_scores(run, method, task_name, stage, n_params):
    """Val pass@k rows per eval of one run."""
    task = TASKS[task_name]
    args = json.loads((run / "args.json").read_text())
    train = task.load(args["dataset"])
    val = {key(p): (p, task.level(p)) for p in task.load(args["val_dataset"])}
    points = dict(eval_points(run, method, n_params))
    rows = periodic_scores(run, "grpo" if method == "grpo" else "sgs", task, train, task, val, steps=sorted(points))
    return [{"task": task_name, "method": method, "stage": stage, "flops": points[r["step"]], **r}
            for r in rows if r["split"] == "val"]


def budgets(df):
    """Per task: B = max self-play FLOPs at step 50 (stage 1), each method's FLOPs at 50, GRPO FLOPs/step."""
    out = []
    at50 = df[(df.stage == STAGE) & (df.step == STEP)].groupby(["task", "method"]).flops.first()
    for task in df.task.unique():
        row = {"task": task, **{f"flops50_{m}": at50.get((task, m)) for m in METHODS}}
        row["budget"] = max(at50.get((task, m), 0) for m in SELF_PLAY)
        row["setter"] = max(SELF_PLAY, key=lambda m: at50.get((task, m), 0))
        g = at50.get((task, "grpo"))
        row["grpo_flops_per_step"] = g / STEP if g else None
        out.append(row)
    return pd.DataFrame(out)


def matched(df, budget):
    """FLOPs-matched rows: per (task, method), the last eval with FLOPs <= B from the flops stage if
    present, else from the 50-step run."""
    out = []
    for (task, method), d in df.groupby(["task", "method"]):
        B = budget.set_index("task").budget[task]
        d = d[d.stage == "flops"] if (d.stage == "flops").any() else d[d.stage == STAGE]
        d = d[d.flops <= B]
        if not d.empty:
            out.append(d[d.step == d.step.max()])
    return pd.concat(out) if out else df.iloc[:0]


def plot(df, budget, k, path, cols=(0, 1, 2, 3), free_y=False):
    """All four columns: rows = tasks. One column: a single row of tasks (free_y autoscales the y-axis)."""
    tasks = [t for t in TASK_NAMES if t in set(df.task)]
    if len(cols) == 1:
        fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.6), squeeze=False)
        panels = {(task, cols[0]): ax for task, ax in zip(tasks, axes[0])}
    else:
        fig, axes = plt.subplots(len(tasks), len(cols), figsize=(4 * len(cols), 3.4 * len(tasks)), squeeze=False)
        panels = {(task, col): ax for task, row in zip(tasks, axes) for col, ax in zip(cols, row)}
    d = df[df.k == k]
    m = matched(df, budget)
    m = m[m.k == k]
    for task in tasks:
        row = [panels.get((task, col)) for col in range(4)]
        B = budget.set_index("task").budget[task]
        dt, mt = d[d.task == task], m[m.task == task]
        # base model = step-0 evals (untrained), averaged over runs
        base = dt[(dt.stage == STAGE) & (dt.step == 0)].groupby(dt.length.astype(str))["pass"].mean()
        base_style = dict(color="0.5", lw=1.5, ls="-.")
        if row[0]:
            lv = base.drop("all", errors="ignore")
            lv = lv.sort_index(key=lambda i: i.astype(int))
            row[0].plot(lv.index.astype(int), lv.values, color="0.5", marker="x", markersize=5, lw=2,
                        label="Base (no training)")
        if row[1]:
            row[1].axhline(base["all"], label="Base (no training)", **base_style)
        for col, level in ((2, "all"), (3, str(HARDEST[task]))):
            if row[col] and level in base:
                row[col].axhline(base[level], **base_style)
        for method, (name, color, marker) in METHODS.items():
            style = dict(color=color, marker=marker, markersize=5, lw=2)
            s50 = dt[(dt.method == method) & (dt.stage == STAGE)]
            if row[0]:
                by_level = s50[(s50.step == STEP) & (s50.length != "all")]
                row[0].plot(by_level.length.astype(int), by_level["pass"], label=name, **style)
                fm = mt[(mt.method == method) & (mt.length != "all")]
                row[0].plot(fm.length.astype(int), fm["pass"], ls="--", alpha=0.7, **style)
            if row[1]:
                curve = s50[s50.length == "all"].sort_values("step")
                row[1].plot(curve.step, curve["pass"], label=name, **style)
            runs = dt[dt.method == method]
            runs = runs[runs.stage == "flops"] if (runs.stage == "flops").any() else runs[runs.stage == STAGE]
            for col, level in ((2, "all"), (3, str(HARDEST[task]))):
                if row[col]:
                    c = runs[runs.length.astype(str) == level].sort_values("flops")
                    row[col].plot(c.flops, c["pass"], **style)
        name = TASK_NAMES[task]
        if row[0] and task == "sorting":
            row[0].set(title=f"{name}: val by length", xlabel="list length", ylabel=f"pass@{k}")
        elif row[0]:
            row[0].set(title=f"{name}: val by level", xlabel="val level (RG 0-3 = 1-4)", ylabel=f"pass@{k}",
                       xticks=[1, 2, 3, 4])
        if row[1]:
            row[1].set(title=f"{name}: all val vs step", xlabel="Solver step", ylabel=f"pass@{k}")
        if row[2]:
            row[2].set(title=f"{name}: all val vs FLOPs", xlabel="training FLOPs", ylabel=f"pass@{k}")
        if row[3]:
            row[3].set(title=f"{name}: hardest level (L{HARDEST[task]}) vs FLOPs", xlabel="training FLOPs",
                       ylabel=f"pass@{k}")
        for ax in row[2:]:
            if ax:
                ax.axvline(B, color="0.5", ls=":", lw=1)
                ax.set_xlim(0, 1.15 * B)   # evals past the budget are not compared
        for ax in row:
            if ax:
                ax.grid(alpha=0.25)
                if free_y:
                    ax.margins(y=0.1)
                else:
                    ax.set_ylim(-0.02, 1.02)
    fig.suptitle(f"Qwen3-4B, trained on the hardest level only: val pass@{k}")
    fig.tight_layout()
    notes = []
    if 0 in cols:
        notes.append(f"solid = step {STEP}, dashed = FLOPs-matched")
    if 2 in cols or 3 in cols:
        notes.append("dotted line = budget B")
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=5,
               frameon=False, title="; ".join(notes) or None)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="for N in the FLOPs estimate")
    ap.add_argument("--budget-only", action="store_true", help="write budget.csv from stage 1 and stop")
    ap.add_argument("--stage", default="steps50",
                    help="step-matched stage steps<N>; the flops stage is read only with steps50")
    args = ap.parse_args()

    n_params = model_params(args.model)
    global STAGE, STEP
    STAGE, STEP = args.stage, int(args.stage.removeprefix("steps"))
    stages = (STAGE,) if args.budget_only or STAGE != "steps50" else (STAGE, "flops")
    pre = "" if STAGE == "steps50" else f"{STAGE}_"   # steps50 keeps its original file names
    rows = []
    for stage in stages:
        for run in sorted((args.results_dir / stage).glob("*/*")):
            task, method = run.parent.name, run.name
            if task in TASK_NAMES and method in METHODS:
                rows += run_scores(run, method, task, stage, n_params)
    df = pd.DataFrame(rows)
    budget = budgets(df)
    budget.to_csv(args.results_dir / f"{pre}budget.csv", index=False)
    print(budget.to_string(index=False))
    if args.budget_only:
        return
    df.to_csv(args.results_dir / f"{pre}scores.csv", index=False)
    for k in (1, 5, 8):
        plot(df, budget, k, args.results_dir / f"rg_ladder_{pre}pass{k}")
        print(f"[plot] wrote {args.results_dir}/rg_ladder_{pre}pass{k}.{{pdf,png}}")
    for col, suffix in ((0, "by_level"), (1, "vs_step")):
        plot(df, budget, 1, args.results_dir / f"rg_ladder_{pre}pass1_{suffix}", cols=(col,), free_y=True)
        print(f"[plot] wrote {args.results_dir}/rg_ladder_{pre}pass1_{suffix}.{{pdf,png}}")


if __name__ == "__main__":
    main()
