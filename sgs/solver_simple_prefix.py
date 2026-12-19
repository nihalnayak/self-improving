"""GRPO Solver baseline for sorting with prefix-reward hints: the hint is in the reward, not the prompt.

Same as sgs.solver_simple (verl GRPO, plain sorting prompt), except the training reward. Train row i gets
a prefix size K = ks[i % len(ks)], ks = range(--k-step, L, --k-step) for a list of length L, and

    5  if the whole list is sorted correctly
    1  else, if the parsed answer's first K numbers equal the first K of the sorted list
    0  otherwise

Validation rows carry no K and get the binary gold check. `acc` is always the binary full-sort check, so
pass@n metrics and the plots (which read acc) are unchanged.

Usage (see files/scripts/sgs_steps_match/grpo_mv_sorting_qwen3_4b.sbatch, K_STEP):
    python -m sgs.solver_simple_prefix --k-step 8 --dataset data/sorting/sorting_1000_L128.jsonl \
        --out-dir runs/grpo_prefix --n-gpus 2
"""

import argparse
import json
import os
from pathlib import Path

import ray
from verl.trainer.main_ppo import run_ppo

from sgs import solver_simple
from sgs.common import ray_runtime_env
from sgs.tasks import Sorting, parse_sorted


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    gold = [int(x) for x in ground_truth]
    pred = parse_sorted(solution_str)
    k = int((extra_info or {}).get("prefix_k") or 0)
    full = pred == gold
    if not k:   # validation rows: binary gold check
        score = float(full)
    else:
        score = 5.0 if full else 1.0 if pred is not None and pred[:k] == gold[:k] else 0.0
    return {"score": score, "acc": float(full), "prefix_k": k}


def write_parquet(targets, path, k_step):
    from datasets import Dataset
    rows = []
    for i, xs in enumerate(targets):
        ks = range(k_step, len(xs), k_step)
        rows.append({"prompt": Sorting.solver_messages(xs),
                     "data_source": f"{Sorting.source}_len_{len(xs)}",
                     "reward_model": {"style": "rule", "ground_truth": sorted(xs)},
                     "extra_info": {"index": i, "prefix_k": ks[i % len(ks)]}})
    Dataset.from_list(rows).to_parquet(str(path))


def main():
    # allow_abbrev=False: otherwise solver_simple's later `--k 8` is read as an abbreviation of --k-step
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--k-step", type=int, required=True, help="prefix sizes K = range(k_step, L, k_step)")
    prefix_args, rest = ap.parse_known_args()
    args, hydra_overrides = solver_simple.parse_args(rest)
    if args.task != "sorting":
        raise SystemExit("solver_simple_prefix supports --task sorting only")
    out_dir = Path(args.out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)

    targets = Sorting.load(args.dataset)
    if args.eval_every is None:
        args.eval_every = max(1, len(targets) // args.train_batch_size)
    (out_dir / "args.json").write_text(json.dumps(
        {**vars(args), "k_step": prefix_args.k_step, "hydra_overrides": hydra_overrides}, indent=2))
    data_path = (out_dir / "data" / "train.parquet").resolve()
    write_parquet(targets, data_path, prefix_args.k_step)
    ks = sorted({len(xs) for xs in targets})
    print(f"[data] {len(targets)} targets from {args.dataset} -> {data_path}; "
          f"K = range({prefix_args.k_step}, L, {prefix_args.k_step}) for L in {ks}", flush=True)
    val_paths = [data_path]
    if args.val_dataset:
        val_paths.append((out_dir / "data" / "val.parquet").resolve())
        solver_simple.write_parquet(Sorting.load(args.val_dataset), val_paths[-1], Sorting, source_prefix="val_")

    cfg = solver_simple.build_config(args, data_path, val_paths, hydra_overrides)
    cfg.reward.custom_reward_function.path = os.path.abspath(__file__)
    ray.init(runtime_env=ray_runtime_env())
    run_ppo(cfg, task_runner_class=solver_simple.SolverTaskRunner)


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles by reference (as in solver_simple).
    from sgs import solver_simple_prefix
    solver_simple_prefix.main()
