"""SGS with a GRPO Solver (off-policy within an iteration), on sorting, built on verl.

Same three models and iteration as `sgs.sgs_simple` (paper Algorithm 1). Only the
Solver update changes:

    sgs_simple   Solver <- REINFORCE½: A = v on problems with s <= 0.5, gpg loss
    sgs_grpo     Solver <- GRPO on all of B ∪ B_synth:
                   A_i = (v_i - mean_k v) / (std_k v + 1e-6)     per k-rollout group
                   PPO clipped ratio vs θ_old log-probs recomputed by the FSDP actor
                   before the update (as verl), token-mean, + β·KL(π_θ || ρ) (low_var_kl)

The KL reference is the frozen Guide ρ: it is the same init model as the Solver
and is never trained, so no fourth model is loaded.

Loop structure is the authors' (full_pipeline.run_iteration: STEP A generate,
STEP B one epoch): all Solver rollouts are sampled once per iteration, then one
pass of mini-batch optimizer steps. Mini-batch 1 is on-policy; later ones are
stale by their step count, which the PPO ratio + clip corrects.
See `sgs.sgs_onpolicy_grpo` for the on-policy variant.

The Conjecturer update matches sgs_simple (REINFORCE, gpg): exact-duplicate conjectures
are dropped, only kept x~ (0 < s <= p70) are scored by the Guide and trained on, with weight
minmax(R_guide * (1 - s)). --legacy-conj restores the old rule (no dedup, R_solve over all
synth, Guide on all, train on all conjectures with R_synth = minmax(R_solve * R_guide)).

--all-targets: one conjecture per target in B (solved or not) instead of only
the unsolved ones, so the Solver trains on |B| + ~|B| problems.

--mini-batch-size counts prompts (as in sgs.solver_simple): each optimizer step
sees mini_batch_size * k sequences, for every model.

File map:
    §1 Args                 sgs_simple's flags + GRPO / all-targets flags
    §2 Config               sgs_simple's verl config, Solver switched to GRPO loss
    §3 GRPO helpers         group advantages, Guide ref log-probs, one Solver update
    §4 SGS-GRPO iteration   steps 1-7
    §5 Runner + main        Ray actor that owns the three Policies and the loop

Usage (4 GPUs; see files/scripts/sgs/sgs_grpo_sorting_qwen3_4b.sbatch):
    python -m sgs.sgs_grpo --dataset files/data/sorting/sorting_1000.jsonl \
        --out-dir runs/sgs_grpo --n-gpus 4
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import ray

from sgs.common import model_params, ray_runtime_env, train_flops
from sgs.sgs_simple import (Policy, build_verl_config, conj_selection, evaluate, guide_score,
                            minmax_or_one, parse_guide, phase, response_stats)
from sgs.tasks import TASKS


# =============================================================================
# §1 Args
# =============================================================================

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SGS with a GRPO Solver with verl")
    ap.add_argument("--task", choices=sorted(TASKS), default="sorting",
                    help="prompts, verifier and data format (sgs/tasks.py)")
    ap.add_argument("--dataset", required=True,
                    help="jsonl of targets (sorting: `list`; lcm: `number1`, `number2`; "
                         "preorder: `inorder`, `postorder`)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B",
                    help="init for Solver, Conjecturer and Guide (separate copies)")
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=0,
                    help="targets per iteration; 0 = full dataset (paper §4.1)")
    ap.add_argument("--all-targets", action="store_true",
                    help="conjecture for every target in B, not only the unsolved ones")
    ap.add_argument("--k", type=int, default=8, help="Solver rollouts per problem (GRPO group size)")
    ap.add_argument("--lr", type=float, default=1e-6, help="Solver and Conjecturer lr")
    ap.add_argument("--mini-batch-size", type=int, default=32,
                    help="prompts per optimizer step (x k sequences), as in solver_simple")
    ap.add_argument("--micro-batch-size-per-gpu", type=int, default=4)
    ap.add_argument("--kl-coef", type=float, default=0.001,
                    help="low_var_kl loss coefficient vs the frozen Guide; 0 = no KL")
    ap.add_argument("--clip-ratio", type=float, default=0.2, help="PPO clip epsilon")
    ap.add_argument("--solve-rate-max", type=float, default=1.0,
                    help="GRPO½: groups with solve rate s > this get zero advantage (1.0 = GRPO, 0.5 = GRPO½)")
    ap.add_argument("--too-easy-frac", type=float, default=0.3,
                    help="top fraction of synth solve rates that gets R_solve=0")
    ap.add_argument("--r-solve", choices=["percentile", "learnability", "rzero"],
                    default="percentile",
                    help="R_solve factor on kept conjectures: percentile = 1-s on 0 < s <= cut (Alg. 1); "
                         "learnability = s(1-s), rzero = 1-2|s-0.5| (R-Zero) on all 0 < s < 1. "
                         "With --legacy-conj, "
                         "percentile = 0 if s=0 or top too-easy-frac, else 1-s, over all synth")
    ap.add_argument("--legacy-conj", action="store_true",
                    help="pre-SGS-match Conjecturer: no dedup, R_solve over all synth "
                         "(0 if s=0 or top too-easy-frac), Guide on all, train on all conjectures")
    ap.add_argument("--lo", type=int, default=0,
                    help="integer range shown to the sorting Conjecturer")
    ap.add_argument("--hi", type=int, default=10000)
    ap.add_argument("--thinking", action="store_true",
                    help="enable_thinking=True in the chat template (all three models)")
    ap.add_argument("--prompt-length", type=int, default=2048)
    ap.add_argument("--solver-response-length", type=int, default=1024)
    ap.add_argument("--conj-response-length", type=int, default=1024)
    ap.add_argument("--guide-response-length", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--no-offload", action="store_true",
                    help="keep FSDP params and optimizer on GPU (no CPU offload)")
    ap.add_argument("--model-dtype", choices=["fp32", "bf16"], default="fp32",
                    help="dtype of FSDP master weights, grads and optimizer state")
    ap.add_argument("--reset-optimizer", action="store_true",
                    help="fresh Adam state (m, v, step) before each update, i.e. every "
                         "iteration (authors' code: reset_trainer=True)")
    ap.add_argument("--save-every", type=int, default=5, help="0 = only at the end")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="per-length evaluation every N iters (and at iter 0); 0 = off")
    ap.add_argument("--eval-n", type=int, default=5, help="samples per target for periodic evaluation")
    ap.add_argument("--val-eval-n", type=int, help="separate sample count for the held-out dataset")
    ap.add_argument("--max-solver-steps", type=int, default=0,
                    help="stop after this many Solver optimizer steps (chunks) in total, mid-"
                         "iteration if needed; that iteration's Conjecturer update still runs. "
                         "sgs_onpolicy_grpo only; 0 = off (run --iters iterations)")
    ap.add_argument("--eval-every-steps", type=int, default=0,
                    help="with --max-solver-steps: eval every N Solver steps (and at step 0)")
    ap.add_argument("--max-flops", type=float, default=0,
                    help="also stop once the training FLOPs estimate (sgs.common.train_flops; eval excluded) "
                         "reaches this, at the first Solver step or iteration end after it; 0 = off")
    ap.add_argument("--eval-every-flops", type=float, default=0,
                    help="eval at the first Solver step after each multiple of this many training FLOPs")
    ap.add_argument("--val-dataset", default=None,
                    help="jsonl of held-out targets to score at each evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default="sgs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args(argv)
    if args.eval_n < 1:
        ap.error("--eval-n must be positive")
    if args.val_eval_n is not None and (args.val_eval_n < 1 or not args.val_dataset):
        ap.error("--val-eval-n needs a positive count and --val-dataset")
    return args


# =============================================================================
# §2 Config
# =============================================================================

def build_configs(args):
    """{tag: verl config}. sgs_simple's config with mini-batch = prompts x k sequences;
    the Solver switches from gpg to verl's GRPO loss (PPO clip, token-mean, KL)."""
    from omegaconf import OmegaConf

    seq_args = argparse.Namespace(**{**vars(args), "mini_batch_size": args.mini_batch_size * args.k})
    cfgs = {tag: build_verl_config(seq_args, tag, resp_len)
            for tag, resp_len in (("solver", args.solver_response_length),
                                  ("conj", args.conj_response_length),
                                  ("guide", args.guide_response_length))}
    a = "actor_rollout_ref.actor"
    for key, val in {"policy_loss.loss_mode": "vanilla",
                     "loss_agg_mode": "token-mean",
                     "clip_ratio": args.clip_ratio,
                     "clip_ratio_low": args.clip_ratio,
                     "clip_ratio_high": args.clip_ratio,
                     "use_kl_loss": args.kl_coef > 0,
                     "kl_loss_coef": args.kl_coef,
                     "kl_loss_type": "low_var_kl"}.items():
        OmegaConf.update(cfgs["solver"], f"{a}.{key}", val)
    return cfgs


# =============================================================================
# §3 GRPO helpers
# =============================================================================

def solve_rate_rewards(rates, too_easy_frac, rng):
    """R_solve per synthetic problem (Alg. 1 lines 12-14).

    0 if s == 0 (too hard) or s is in the top `too_easy_frac` of the batch's
    solve rates (too easy); otherwise 1 - s. Ties at the cut are broken randomly.
    """
    rates = np.asarray(rates, dtype=float)
    n = len(rates)
    order = sorted(range(n), key=lambda i: (-rates[i], rng.random()))
    too_easy = set(order[:math.ceil(too_easy_frac * n)])
    return np.array([0.0 if (rates[i] == 0 or i in too_easy) else 1.0 - rates[i]
                     for i in range(n)])


def minmax(r):
    """§G.5: linearly normalize rewards to [0, 1] within the batch (all-equal -> 0)."""
    r = np.asarray(r, dtype=float)
    span = r.max() - r.min() if len(r) else 0.0
    return (r - r.min()) / span if span > 0 else np.zeros_like(r)


def grpo_advantages(v, k):
    """Per-rollout GRPO advantage (v - group mean) / (group std + 1e-6), groups of k
    consecutive rollouts (verl compute_grpo_outcome_advantage: unbiased std)."""
    g = np.asarray(v, dtype=float).reshape(-1, k)
    std = g.std(axis=1, ddof=1, keepdims=True) if k > 1 else np.zeros((len(g), 1))
    return ((g - g.mean(axis=1, keepdims=True)) / (std + 1e-6)).reshape(-1)


def solver_grpo_update(t, args, solver, guide, rollouts, v, timing, adv_scale=None):
    """GRPO update of the Solver on all `rollouts` (groups of k). Returns metrics.
    adv_scale: optional per-rollout multiplier on the advantages.
    --solve-rate-max < 1 (GRPO½): groups with solve rate s > it get zero advantage, as s = 1 groups do."""
    m = {}
    adv = grpo_advantages(v, args.k)
    if adv_scale is not None:
        adv = adv * adv_scale
    if args.solve_rate_max < 1:   # GRPO½: zero the advantage of groups with s > solve_rate_max
        easy = np.asarray(v, dtype=float).reshape(-1, args.k).mean(axis=1) > args.solve_rate_max
        adv = adv * np.repeat(~easy, args.k)
        m["solver/frac_easy_groups"] = float(easy.mean())
    m["solver/frac_zero_adv_groups"] = float((np.abs(adv.reshape(-1, args.k)).sum(1) == 0).mean())
    m["solver/n_opt_steps"] = 0
    if not np.any(adv):
        return m
    ref = None
    if args.kl_coef > 0:
        with phase(t, "solver_ref", timing, f"{len(v)} rollouts (Guide = KL reference)"):
            ref = guide.log_probs(rollouts)
    steps = math.ceil(len(v) / solver.mini_batch_size)
    with phase(t, "solver_update", timing, f"{len(v)} rows -> {steps} optimizer steps "
               f"(mini-batch {solver.mini_batch_size})"):
        m.update({f"solver/{key}": val for key, val in
                  solver.update(rollouts, np.arange(len(v)), adv, ref_log_probs=ref).items()})
    m["solver/n_opt_steps"] = steps
    return m


# =============================================================================
# §4 SGS-GRPO iteration (paper Algorithm 1, GRPO Solver)
# =============================================================================

def conjecture(t, args, targets, ids, todo, conj, timing):
    """Step 2: one conjecture per target in `todo`. Returns (rollouts, records).
    Unless --legacy-conj, exact duplicates of a target in B (`ids`) or of an earlier
    conjecture get problem None (as sgs_simple)."""
    task = TASKS[args.task]
    conj_rollouts, conj_texts = None, []
    if todo:
        with phase(t, "conj_gen", timing, f"{len(todo)} prompts"):
            conj_rollouts, conj_texts = conj.generate(
                [task.conj_messages(targets[i], args.lo, args.hi) for i in todo], n=1, step=t)
    seen = {json.dumps(targets[i]) for i in ids}
    conjs = []   # one record per prompted target, aligned with conj_rollouts rows
    for row, (i, text) in enumerate(zip(todo, conj_texts)):
        statement, problem = task.conjecture(text)   # problem None if unparsable / invalid
        if problem is not None and not args.legacy_conj:
            if json.dumps(problem) in seen:
                problem = None   # sgs_simple: drop exact duplicates of a target or conjecture
            else:
                seen.add(json.dumps(problem))
        conjs.append({"row": row, "target_idx": i, "target": targets[i], "completion": text,
                      "statement": statement, "problem": problem})
    return conj_rollouts, conjs


def reward_and_update_conj(t, args, conjs, synth, synth_rates, conj_rollouts, conj, guide,
                           rng, timing):
    """Steps 4, 5, 7 (as sgs_simple; --legacy-conj: the old rule). Returns metrics."""
    if args.legacy_conj:
        return legacy_reward_and_update_conj(t, args, conjs, synth, synth_rates, conj_rollouts,
                                             conj, guide, rng, timing)
    task = TASKS[args.task]
    m = {}
    for c, s in zip(synth, synth_rates):
        c["solve_rate"] = float(s)

    # --- step 4: Guide reviews only kept x~ (0 < s <= p70; learnability/rzero: 0 < s < 1)
    picked = [c for c, keep in zip(synth, conj_selection(synth_rates, args.too_easy_frac, args.r_solve)) if keep]
    if picked:
        with phase(t, "guide_gen", timing, f"{len(picked)} pairs"):
            _, guide_texts = guide.generate(
                [task.guide_messages(c["target"], c["statement"]) for c in picked], n=1, step=t)
        for c, text in zip(picked, guide_texts):
            c["guide_completion"], c["guide_scores"] = text, parse_guide(text)
        parsed = [guide_score(c["guide_scores"]) for c in picked if c["guide_scores"] is not None]
        for c in picked:   # sgs_simple: an unparsable review gets the batch mean of parsed reviews
            c["r_guide"] = (guide_score(c["guide_scores"]) if c["guide_scores"] is not None
                            else float(np.mean(parsed)) if parsed else 0.0)

    # --- step 5: weight = minmax_or_one(R_guide * f(s)) over kept x~ ---------
    s = np.array([c["solve_rate"] for c in picked])
    f = {"percentile": 1 - s, "learnability": s * (1 - s),
         "rzero": 1 - 2 * np.abs(s - 0.5)}[args.r_solve]
    w = minmax_or_one([c["r_guide"] * fi for c, fi in zip(picked, f)]) if picked else []
    for c, fi, wi in zip(picked, f, w):
        c["r_solve"], c["r_synth"] = float(fi), float(wi)

    # --- step 7: Conjecturer REINFORCE on kept x~ only -----------------------
    m["conj/n_opt_steps"] = 0
    if picked:
        steps = math.ceil(len(picked) / conj.mini_batch_size)
        with phase(t, "conj_update", timing, f"{len(picked)} rows -> {steps} optimizer steps "
                   f"(mini-batch {conj.mini_batch_size})"):
            if args.reset_optimizer:
                conj.reset_optimizer()
            m.update({f"conj/{key}": val for key, val in conj.update(
                conj_rollouts, [c["row"] for c in picked], list(w), mask_pad=True).items()})
        m["conj/n_opt_steps"] = steps

    if conj_rollouts is not None:
        m["conj/response_len_mean"], m["conj/response_clip_frac"] = response_stats(conj_rollouts)
    m.update({
        "conj/n_generated": len(conjs),
        "conj/parse_rate": len(synth) / max(1, len(conjs)),
        "conj/n_picked": len(picked),
        # mean difficulty level: list length (sorting) / operand digits (lcm) / nodes (preorder)
        "conj/mean_len": float(np.mean([task.level(c["problem"]) for c in synth])) if synth else 0.0,
        "synth/mean_solve_rate": float(np.mean(synth_rates)) if synth else 0.0,
        "synth/frac_s0": float((np.asarray(synth_rates) == 0).mean()) if synth else 0.0,
        "synth/frac_s1": float((np.asarray(synth_rates) == 1).mean()) if synth else 0.0,
        "synth/mean_r_solve": float(f.mean()) if picked else 0.0,
        "synth/mean_r_guide": float(np.mean([c["r_guide"] for c in picked])) if picked else 0.0,
        "guide/parse_rate": (float(np.mean([c["guide_scores"] is not None for c in picked]))
                             if picked else 0.0),
    })
    return m


def legacy_reward_and_update_conj(t, args, conjs, synth, synth_rates, conj_rollouts, conj, guide,
                                  rng, timing):
    """Pre-SGS-match steps 4, 5, 7 (--legacy-conj): Guide on all synth, R_solve over all synth,
    Conjecturer trained on all conjectures with R_synth = minmax(R_solve * R_guide). Returns metrics."""
    task = TASKS[args.task]
    m = {}
    for c, s in zip(synth, synth_rates):
        c["solve_rate"] = float(s)

    # --- step 4: Guide scores each (target, conjecture) pair -----------------
    if synth:
        with phase(t, "guide_gen", timing, f"{len(synth)} pairs"):
            _, guide_texts = guide.generate(
                [task.guide_messages(c["target"], c["statement"]) for c in synth], n=1, step=t)
        for c, text in zip(synth, guide_texts):
            c["guide_completion"] = text
            c["guide_scores"] = parse_guide(text)
            c["r_guide"] = guide_score(c["guide_scores"])

    # --- step 5: R_synth = minmax(R_solve * R_guide) -------------------------
    r_solve = solve_rate_rewards(synth_rates, args.too_easy_frac, rng) if synth else np.zeros(0)
    if synth and args.r_solve == "learnability":
        r_solve = synth_rates * (1 - synth_rates)
    elif synth and args.r_solve == "rzero":
        r_solve = 1 - 2 * np.abs(synth_rates - 0.5)
    for c, rs in zip(synth, r_solve):
        c["r_solve"] = float(rs)
        c["r_synth_raw"] = rs * c["r_guide"]
    raw = np.array([c.get("r_synth_raw", 0.0) for c in conjs])  # unparsable -> 0
    r_synth = minmax(raw)
    for c, r in zip(conjs, r_synth):
        c["r_synth"] = float(r)

    # --- step 7: Conjecturer REINFORCE (A = normalized R_synth) --------------
    m["conj/n_opt_steps"] = 0
    if r_synth.sum() > 0:
        steps = math.ceil(len(conjs) / conj.mini_batch_size)
        with phase(t, "conj_update", timing, f"{len(conjs)} rows -> {steps} optimizer steps "
                   f"(mini-batch {conj.mini_batch_size})"):
            if args.reset_optimizer:
                conj.reset_optimizer()
            m.update({f"conj/{key}": val for key, val in
                      conj.update(conj_rollouts, np.arange(len(conjs)), r_synth).items()})
        m["conj/n_opt_steps"] = steps

    if conj_rollouts is not None:
        m["conj/response_len_mean"], m["conj/response_clip_frac"] = response_stats(conj_rollouts)
    m.update({
        "conj/n_generated": len(conjs),
        "conj/parse_rate": len(synth) / max(1, len(conjs)),
        # mean difficulty level: list length (sorting) / operand digits (lcm) / nodes (preorder)
        "conj/mean_len": float(np.mean([task.level(c["problem"]) for c in synth])) if synth else 0.0,
        "synth/mean_solve_rate": float(np.mean(synth_rates)) if synth else 0.0,
        "synth/frac_s0": float((synth_rates == 0).mean()) if synth else 0.0,
        "synth/frac_s1": float((synth_rates == 1).mean()) if synth else 0.0,
        "synth/mean_r_solve": float(r_solve.mean()) if synth else 0.0,
        "synth/mean_r_guide": float(np.mean([c["r_guide"] for c in synth])) if synth else 0.0,
        "synth/mean_r_synth_raw": float(raw.mean()) if len(raw) else 0.0,
        "guide/parse_rate": (float(np.mean([c["guide_scores"] is not None for c in synth]))
                             if synth else 0.0),
    })
    return m


def batch_ids(args, targets, solved, rng):
    """Step 1: batch B and the targets that get a conjecture."""
    ids = list(range(len(targets)))
    if args.batch_size:
        ids = rng.sample(ids, min(args.batch_size, len(ids)))
    unsolved = [i for i in ids if not solved[i]]
    return ids, unsolved, (ids if args.all_targets else unsolved)


def target_metrics(ids, unsolved, rates, solved):
    n_t = len(ids)
    return {
        "cumulative_solve_rate": float(np.mean(solved)),
        "targets/batch_size": n_t,
        "targets/n_unsolved_before": len(unsolved),
        "targets/mean_solve_rate": float(rates[:n_t].mean()) if n_t else 0.0,
        "targets/frac_any_correct": float((rates[:n_t] > 0).mean()) if n_t else 0.0,
    }


def sgs_grpo_iteration(t, args, targets, solved, solver, conj, guide, rng):
    """Run one SGS-GRPO iteration in place on `solved`. Returns (metrics, sample records)."""
    m, timing = {}, {}
    task = TASKS[args.task]

    # --- steps 1-2: batch B, conjectures -------------------------------------
    ids, unsolved, todo = batch_ids(args, targets, solved, rng)
    conj_rollouts, conjs = conjecture(t, args, targets, ids, todo, conj, timing)
    synth = [c for c in conjs if c["problem"] is not None]

    # --- step 3: k Solver rollouts on B ∪ B_synth, all from θ_old ------------
    problems = [targets[i] for i in ids] + [c["problem"] for c in synth]
    k = args.k
    with phase(t, "solver_gen", timing,
               f"{len(problems)} problems x {k} = {len(problems) * k} rollouts"):
        sol_rollouts, sol_texts = solver.generate([task.solver_messages(p) for p in problems],
                                                  n=k, step=t)
    v = np.array([float(task.verify(sol_texts[j], problems[j // k]))
                  for j in range(len(sol_texts))])
    rates = v.reshape(len(problems), k).mean(axis=1)
    for pos, i in enumerate(ids):
        solved[i] = solved[i] or bool(rates[pos] > 0)
    synth_rates = rates[len(ids):]

    # --- step 6: Solver GRPO on all of B ∪ B_synth (one pass, off-policy) ----
    if args.reset_optimizer:
        solver.reset_optimizer()
    m.update(solver_grpo_update(t, args, solver, guide, sol_rollouts, v, timing))
    m["solver/n_train_rollouts"] = len(v)
    m["solver/n_train_correct"] = int(v.sum())

    # --- steps 4, 5, 7: Guide, rewards, Conjecturer --------------------------
    m.update(reward_and_update_conj(t, args, conjs, synth, synth_rates, conj_rollouts, conj,
                                    guide, rng, timing))

    # --- metrics -------------------------------------------------------------
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = response_stats(sol_rollouts)
    m.update(target_metrics(ids, unsolved, rates, solved))
    solver_examples = [{"problem": problems[j // k], "completion": sol_texts[j], "correct": bool(v[j])}
                       for j in range(0, len(sol_texts), max(1, len(sol_texts) // 8))]
    return m, {"conjectures": conjs, "solver_examples": solver_examples}


# =============================================================================
# §5 Runner + main
# =============================================================================

@ray.remote(num_cpus=1)
class GRPORunner:
    """Owns the three models and the training loop (verl's managers expect to
    be driven from inside a Ray actor). `iteration` is the per-iteration function,
    so sgs_onpolicy_grpo reuses this runner; `build` (default build_configs) makes the
    {tag: verl config} dict, so sgs_simple reuses it too."""

    def run(self, args, iteration, build=None):
        from tqdm import tqdm
        from transformers import AutoTokenizer
        from verl.single_controller.ray import RayResourcePool
        from verl.utils.profiler.performance import simple_timer

        rng = random.Random(args.seed)
        out_dir = Path(args.out_dir)
        (out_dir / "samples").mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_samples").mkdir(parents=True, exist_ok=True)
        (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

        task = TASKS[args.task]
        targets = task.load(args.dataset)
        solved = [False] * len(targets)
        print(f"[data] {len(targets)} {args.task} targets from {args.dataset}", flush=True)
        val_targets = task.load(args.val_dataset) if args.val_dataset else None
        if val_targets:
            print(f"[data] {len(val_targets)} val targets from {args.val_dataset}", flush=True)

        tok = AutoTokenizer.from_pretrained(args.model)
        # All three models share every GPU (sequential phases + vLLM sleep + FSDP offload).
        pool = RayResourcePool(process_on_nodes=[args.n_gpus], use_gpu=True,
                               max_colocate_count=3, name_prefix="sgs")
        policies = {}
        for tag, cfg in (build or build_configs)(args).items():
            print(f"[init] {tag}", flush=True)
            policies[tag] = Policy(tag, cfg, pool, tok)
        solver, conj, guide = policies["solver"], policies.get("conj"), policies["guide"]
        n_params = model_params(args.model)   # all three models are copies of args.model

        def compute():
            """Cumulative training compute so far, over every model (eval generation excluded)."""
            fwd = sum(p.fwd_tokens for p in policies.values())
            train = sum(p.train_tokens for p in policies.values())
            return {"tokens/fwd": fwd, "tokens/train": train, "flops": train_flops(n_params, fwd, train)}

        wandb = None
        if not args.no_wandb:
            import wandb
            wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args),
                       dir=str(out_dir))
            print(f"[wandb] {wandb.run.url}", flush=True)

        def run_eval(t, step=None):
            """step = cumulative Solver steps (--max-solver-steps mode), else None."""
            ev, rows = evaluate(t, targets, solver, n=args.eval_n, task=task)
            if val_targets:
                val_ev, val_rows = evaluate(t, val_targets, solver, n=args.val_eval_n or args.eval_n,
                                            prefix="val", task=task)
                ev.update(val_ev)
                rows += val_rows
            name = f"iter_{t:04d}" if step is None else f"step_{step:04d}"
            with open(out_dir / "eval_samples" / f"{name}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"[eval {name}] " + " ".join(f"{k}={v:.4g}" for k, v in ev.items()), flush=True)
            with open(out_dir / f"eval_pass{args.eval_n}.jsonl", "a") as f:
                f.write(json.dumps({"iter": t, **({} if step is None else {"step": step}), **ev,
                                    **compute()}) + "\n")
            return ev

        # --max-solver-steps / --max-flops: count Solver optimizer steps across iterations; the
        # iteration calls solver_step(t) after each one, which evals every --eval-every-steps (and
        # after each --eval-every-flops multiple) and returns True once either budget is spent.
        # wandb is then keyed by Solver step.
        steps_mode = args.max_solver_steps > 0 or args.max_flops > 0
        done = 0
        next_flops_eval = args.eval_every_flops

        def budget_spent():
            return ((args.max_solver_steps > 0 and done >= args.max_solver_steps)
                    or (args.max_flops > 0 and compute()["flops"] >= args.max_flops))

        def solver_step(t):
            nonlocal done, next_flops_eval
            done += 1
            flops, spent = compute()["flops"], budget_spent()
            due = bool(args.eval_every_steps and done % args.eval_every_steps == 0)
            if args.eval_every_flops and flops >= next_flops_eval:
                due = True
                while next_flops_eval <= flops:
                    next_flops_eval += args.eval_every_flops
            if due or (spent and args.max_flops > 0):
                ev = run_eval(t, done)
                if wandb is not None:   # commit=False: the iteration's row may share this step
                    wandb.log(ev, step=done, commit=False)
            return spent

        if args.eval_every or (steps_mode and (args.eval_every_steps or args.eval_every_flops)):
            ev = run_eval(0, 0 if steps_mode else None)
            if wandb is not None:
                wandb.log(ev, step=0, commit=True)

        hook = {"solver_step": solver_step} if steps_mode else {}
        pbar = tqdm(total=args.iters, desc="Training Progress")
        for t in range(1, args.iters + 1):
            t0 = time.time()
            metrics, samples = iteration(t, args, targets, solved, solver, conj, guide, rng, **hook)
            last = t == args.iters or (steps_mode and budget_spent())
            if steps_mode:
                metrics["solver/total_steps"] = done
            metrics.update(compute())
            timing = {}
            if args.eval_every and t % args.eval_every == 0:
                with simple_timer("eval", timing):
                    metrics.update(run_eval(t))
            if (args.save_every and t % args.save_every == 0) or last:
                with simple_timer("save", timing):
                    for tag in [x for x in ("solver", "conj") if x in policies]:
                        policies[tag].save(out_dir / "ckpt" / f"iter_{t:04d}" / tag, t)
                    (out_dir / "solved.json").write_text(json.dumps(solved))
            metrics.update({f"timing_s/{key}": val for key, val in timing.items()})
            metrics["iter"], metrics["time/iter_sec"] = t, time.time() - t0
            print(f"[iter {t}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in sorted(metrics.items())), flush=True)
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(metrics) + "\n")
            with open(out_dir / "synthetic.jsonl", "a") as f:
                for c in samples["conjectures"]:
                    if c["problem"] is not None:
                        f.write(json.dumps({"iter": t, "unsolved": c["target"],
                                            "synthetic": c["problem"]}) + "\n")
            with open(out_dir / "samples" / f"iter_{t:04d}.json", "w") as f:
                json.dump(samples, f, indent=1)
            if wandb is not None:
                wandb.log(metrics, step=done if steps_mode else t, commit=True)
            pbar.set_postfix(solve_rate=f"{metrics['cumulative_solve_rate']:.3f}",
                             n_train=metrics["solver/n_train_rollouts"],
                             iter_sec=f"{metrics['time/iter_sec']:.0f}")
            pbar.update(1)
            if last:
                break
        pbar.close()

        if wandb is not None:
            wandb.finish()


def main():
    args = parse_args()
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, sgs_grpo_iteration))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference
    # (`sgs.sgs_grpo.X`) instead of by value from `__main__`.
    from sgs import sgs_grpo
    sgs_grpo.main()
