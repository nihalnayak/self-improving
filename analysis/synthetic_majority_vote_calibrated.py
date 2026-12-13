"""Calibrated majority-vote label accuracy on iter-1 synthetic problems (150-step SGS gold runs).

Per task: base --model pass@1 (mean over k=8 samples) per level on the calibration set, then
k=8 samples on every distinct iteration-1 synthetic problem. A problem gets an MV label
(sgs.sgs_onpolicy_grpo_majority_vote.majority_vote; no threshold, 0.5, 0.75) only if pass@1 at
the closest calibration level (ties -> harder level) is >= --min-calib-acc (0.75); otherwise
"gated". Each row is then correct / incorrect / below threshold / gated.

Outputs (under --out-dir):
    calib_pass1.csv / .pdf / .png   per-(task, level) pass@1 on the calibration set
    mv_calibrated.csv               per-(task, threshold) counts and fractions
    mv_calibrated.pdf / .png        stacked bars per task
    calib_samples_<task>.jsonl, mv_samples_<task>.jsonl   eval_sort rows

Usage:
    python -m analysis.synthetic_majority_vote_calibrated [--model Qwen/Qwen3-4B] [--min-calib-acc 0.75]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM  # noqa: E402

from analysis.synthetic_difficulty import key  # noqa: E402
from analysis.synthetic_majority_vote import K, RUNS  # noqa: E402
from sgs import eval_sort  # noqa: E402
from sgs.sgs_onpolicy_grpo_majority_vote import majority_vote  # noqa: E402
from sgs.tasks import TASKS  # noqa: E402

CALIB = {"sorting": "data/sorting/sorting_calib_1600_step8_seed2.jsonl",
         "lcm_wo_coprime": "data/lcm_wo_coprime/lcm_wo_coprime_calib_1600_step2_seed2.jsonl",
         "preorder": "data/preorder/preorder_calib_1600_step8_seed2.jsonl"}
THRESHOLDS = {"MV": 0.0, "MV ≥ 0.5": 0.5, "MV ≥ 0.75": 0.75}
OUTCOMES = {"correct": "tab:green", "incorrect": "tab:red", "below": "tab:gray", "gated": "tab:orange"}


def closest(levels, L):
    """Calibration level nearest to L; ties -> the harder (higher) level."""
    return min(levels, key=lambda c: (abs(c - L), -c))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", type=Path, default=Path("/n/netscratch/dam_lab/Lab/nnayak1/sgs/runs"))
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/sgs/synthetic_majority_vote_calibrated"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="base Solver for the k samples")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--min-calib-acc", type=float, default=0.75,
                    help="accept MV only if calib pass@1 at the closest level is >= this")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = None
    stats, calib_stats = [], []
    for task_name, (config, job) in RUNS.items():
        task = TASKS[task_name]
        (run,) = args.runs_root.glob(f"*/*-j{job}")
        with open(run / "synthetic.jsonl") as f:   # json, not load_dataset: lcm ints overflow float64
            problems = [r["synthetic"] for r in map(json.loads, f) if r["iter"] == 1]
        uniq = list({key(p): p for p in problems}.values())
        print(f"[load] {task_name}: {len(problems)} iter-1 rows, {len(uniq)} distinct from {run.name}")

        ev = eval_sort.parse_args(["--checkpoints", args.model, "--task", task_name, "--n", str(K),
                                   "--gpu-memory-utilization", str(args.gpu_memory_utilization)])
        if llm is None:
            llm = LLM(model=args.model, dtype="bfloat16", max_model_len=ev.max_model_len,
                      gpu_memory_utilization=ev.gpu_memory_utilization,
                      enable_prefix_caching=True, disable_log_stats=True, seed=ev.seed)

        # --- calibration: pass@1 (mean over K samples) per level ---------------
        _, calib_rows = eval_sort.evaluate(llm, tok, task.load(CALIB[task_name]), ev)
        with open(args.out_dir / f"calib_samples_{task_name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in calib_rows)
        acc = pd.DataFrame({"level": [r["level"] for r in calib_rows],
                            "p": [np.mean(r["correct"]) for r in calib_rows]}).groupby("level")["p"].mean()
        calib_stats += [{"task": task_name, "level": L, "pass1": p} for L, p in acc.items()]
        print(f"[calib] {task_name}: " + ", ".join(f"{L}={p:.2f}" for L, p in acc.items()))
        ok = {L: acc[closest(acc.index, L)] >= args.min_calib_acc for L in {task.level(p) for p in uniq}}

        # --- synthetic: MV labels, gated by calibration ---------------------------
        _, rows = eval_sort.evaluate(llm, tok, uniq, ev)
        with open(args.out_dir / f"mv_samples_{task_name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        texts = [t for r in rows for t in r["completions"]]
        for label, ratio in THRESHOLDS.items():
            _, _, picks = majority_vote(texts, K, ratio, task)
            outcome = {key(p): "gated" if not ok[task.level(p)] else "below" if i is None else
                       "correct" if task.verify(texts[i], p) else "incorrect"
                       for p, i in zip(uniq, picks)}
            counts = pd.Series([outcome[key(p)] for p in problems]).value_counts()
            stats.append({"task": task_name, "config": config, "threshold": label, "n": len(problems),
                          **{f"n_{o}": int(counts.get(o, 0)) for o in OUTCOMES},
                          **{f"frac_{o}": counts.get(o, 0) / len(problems) for o in OUTCOMES}})
            print(f"[mv] {task_name} {label}: " + ", ".join(f"{o}={stats[-1][f'frac_{o}']:.3f}" for o in OUTCOMES))

    cdf = pd.DataFrame(calib_stats)
    cdf.to_csv(args.out_dir / "calib_pass1.csv", index=False)
    fig, axes = plt.subplots(1, len(RUNS), figsize=(4 * len(RUNS), 3.5), sharey=True)
    for ax, task_name in zip(axes, RUNS):
        d = cdf[cdf["task"] == task_name]
        ax.plot(d["level"], d["pass1"], marker="o")
        ax.axhline(args.min_calib_acc, color="k", ls="--", lw=1)
        ax.set_title(task_name)
        ax.set_xlabel(TASKS[task_name].level_name[0])
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"Calib pass@1 ({args.model.split('/')[-1]}, k={K})")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"calib_pass1.{ext}", dpi=300, bbox_inches="tight")

    df = pd.DataFrame(stats)
    df.to_csv(args.out_dir / "mv_calibrated.csv", index=False)
    legend = {"below": "below threshold", "gated": f"gated (calib pass@1 < {args.min_calib_acc})"}
    fig, axes = plt.subplots(1, len(RUNS), figsize=(4 * len(RUNS), 4), sharey=True)
    for ax, (task_name, (config, _)) in zip(axes, RUNS.items()):
        d = df[df["task"] == task_name]
        bottom = 0
        for o, color in OUTCOMES.items():
            ax.bar(d["threshold"], d[f"frac_{o}"], bottom=bottom, color=color, label=legend.get(o, o))
            bottom = bottom + d[f"frac_{o}"].to_numpy()
        ax.set_title(f"{task_name} (train {config.removeprefix('L')})")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(f"Fraction of iter-1 synthetic problems ({args.model.split('/')[-1]}, k={K})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"mv_calibrated.{ext}", dpi=300, bbox_inches="tight")
    print(f"[plot] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
