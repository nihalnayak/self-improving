"""GRPO Solver baseline with majority-vote rewards only (no gold labels in training).

Same as sgs.solver_simple (verl GRPO), except the training reward: the k rollouts of a prompt vote over
their parsed answers, as sgs.sgs_onpolicy_grpo_majority_vote.majority_vote:

    mode, count = most common parsed answer (unparsable answers never vote)
    count / k >= --mv-ratio  ->  reward 1[answer == mode]
    otherwise                ->  reward 0 for all k (zero GRPO advantage)

--mv-ratio 0 is plain MV (every prompt with a parsable answer is labelled).

--label-acc P simulates label accuracy P; no vote is taken (--mv-ratio is then ignored): per prompt, with
probability P the label is gold (reward = gold check); otherwise it is the most common incorrect parsed rollout
answer (reward 1[answer == it]; all 0 if no incorrect parsable answer). --label-acc 1 is gold GRPO. verl scores rollouts one at a
time, so compute_score below only returns the gold check (kept as token_level_scores, logged as
critic/score/mean) and the parsed answer; the vote replaces token_level_rewards right before verl's
compute_advantage (logged as critic/rewards/mean). Validation is gold-scored, as in solver_simple.

Usage (see files/scripts/sgs_steps_match/grpo_mv_sorting_qwen3_4b.sbatch):
    python -m sgs.solver_simple_mv --mv-ratio 0.5 --k 32 --dataset data/sorting/sorting_1000_step8.jsonl \
        --out-dir runs/grpo_mv --n-gpus 2
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import ray
import torch
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo import ray_trainer

from sgs import solver_simple
from sgs.common import ray_runtime_env
from sgs.tasks import TASK_BY_SOURCE, TASKS


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Gold check (logging and validation only) + parsed answer for the vote ("" if unparsable)."""
    task = TASK_BY_SOURCE[data_source.removeprefix("val_").rsplit("_len_", 1)[0]]
    score = float(task.check(solution_str, ground_truth))
    pred = task.parse(solution_str)
    return {"score": score, "acc": score, "mv_pred": "" if pred is None else json.dumps(pred, default=str)}


def mv_compute_advantage(ratio, label_acc=None, orig=ray_trainer.compute_advantage):
    """verl's compute_advantage, with token_level_rewards replaced by the per-prompt majority vote, or (with
    `label_acc`) by a simulated label that is gold with probability label_acc."""
    rng = np.random.default_rng(0)

    def compute_advantage(data, *args, **kwargs):
        preds, uids = data.non_tensor_batch["mv_pred"], data.non_tensor_batch["uid"]
        gold = data.batch["token_level_scores"].sum(-1).cpu().numpy()
        groups = defaultdict(list)
        for i, uid in enumerate(uids):
            groups[uid].append(i)
        v, labelled, label_ok = np.zeros(len(preds)), 0, 0
        for rows in groups.values():
            if label_acc is not None:
                if rng.random() < label_acc:
                    v[rows] = gold[rows]
                    labelled += 1
                    label_ok += 1
                else:
                    wrong = Counter(preds[i] for i in rows if preds[i] and gold[i] < 0.5)
                    if wrong:
                        mode = wrong.most_common(1)[0][0]
                        v[rows] = [float(preds[i] == mode) for i in rows]
                        labelled += 1
                continue
            votes = Counter(preds[i] for i in rows if preds[i])
            mode, count = votes.most_common(1)[0] if votes else (None, 0)
            if not votes or count / len(rows) < ratio:
                continue
            v[rows] = [float(preds[i] == mode) for i in rows]
            labelled += 1
            label_ok += gold[next(i for i in rows if preds[i] == mode)] > 0.5
        rewards = torch.zeros_like(data.batch["token_level_rewards"])
        last = data.batch["response_mask"].sum(-1).long() - 1
        rewards[torch.arange(len(v)), last] = torch.as_tensor(v, dtype=rewards.dtype, device=rewards.device)
        data.batch["token_level_rewards"] = rewards
        print(f"[mv] ratio={ratio} label_acc_target={label_acc} prompts={len(groups)} frac_labelled={labelled / len(groups):.3f} "
              f"label_acc={label_ok / max(labelled, 1):.3f} mv_reward_mean={v.mean():.3f} "
              f"gold_reward_mean={gold.mean():.3f}", flush=True)
        return orig(data, *args, **kwargs)

    return compute_advantage


@ray.remote(num_cpus=1)
class MVSolverTaskRunner(solver_simple.SolverTaskRunner.__ray_metadata__.modified_class):
    """solver_simple's TaskRunner + the MV reward (patched in the actor: the class is pickled by value)."""

    def run(self, config):
        ray_trainer.compute_advantage = mv_compute_advantage(config.trainer.mv_ratio, config.trainer.get("label_acc"))
        return super().run(config)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--mv-ratio", type=float, default=0.0, help="min majority agreement to label a prompt")
    ap.add_argument("--label-acc", type=float, help="simulated label accuracy: the label is gold with this "
                    "probability, else the most common incorrect rollout answer; no vote is taken")
    mv_args, rest = ap.parse_known_args()
    args, hydra_overrides = solver_simple.parse_args(rest)
    out_dir = Path(args.out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)

    task = TASKS[args.task]
    targets = task.load(args.dataset)
    if args.eval_every is None:
        args.eval_every = max(1, len(targets) // args.train_batch_size)
    (out_dir / "args.json").write_text(json.dumps(
        {**vars(args), "mv_ratio": mv_args.mv_ratio, "label_acc": mv_args.label_acc, "hydra_overrides": hydra_overrides}, indent=2))
    data_path = (out_dir / "data" / "train.parquet").resolve()
    solver_simple.write_parquet(targets, data_path, task)
    print(f"[data] {len(targets)} targets from {args.dataset} -> {data_path}", flush=True)
    val_paths = [data_path]
    if args.val_dataset:
        val_paths.append((out_dir / "data" / "val.parquet").resolve())
        solver_simple.write_parquet(task.load(args.val_dataset), val_paths[-1], task, source_prefix="val_")

    cfg = solver_simple.build_config(args, data_path, val_paths,
                                     [*hydra_overrides, f"+trainer.mv_ratio={mv_args.mv_ratio}",
                                      *([f"+trainer.label_acc={mv_args.label_acc}"] if mv_args.label_acc is not None else [])])
    cfg.reward.custom_reward_function.path = os.path.abspath(__file__)
    ray.init(runtime_env=ray_runtime_env())
    run_ppo(cfg, task_runner_class=MVSolverTaskRunner)


if __name__ == "__main__":
    main()
