"""On-policy SGS-GRPO with majority-vote rewards on synthetic problems (any --task).

Same as `sgs.sgs_onpolicy_grpo` except synthetic problems x~ from the Conjecturer
are scored without ground truth. For each x~, the k Solver rollouts vote:

    mode, count = most common parsed answer (unparsable answers never vote)
    agree = count / k
    agree >= --mv-ratio  ->  v_j = 1[answer_j == mode]      (pseudo-label = mode)
    otherwise            ->  v_j = 0 for all k              (zero GRPO advantage)

This replaces ground truth for synthetic problems in both places it was used:
the Solver GRPO reward, and s(x~) for the Conjecturer's R_solve (synth_eval).
Targets keep the ground-truth check. `synth/mv_label_acc` and `synth/gt_solve_rate`
compare with ground truth for logging only.

At --mv-ratio 1.0, passing groups are unanimous (zero advantage) and s(x~) is 0 or 1,
so R_solve is always 0 and the Conjecturer never updates.

--label-acc P (instead of --mv-ratio) simulates label accuracy P; no vote is taken. Per x~, with
probability P the label is gold (v_j = ground-truth check); otherwise it is the most common incorrect
parsed rollout answer (v_j = 1[answer_j == it]; all 0 if no parsable answer is wrong). As with MV, it
replaces ground truth in both the Solver reward and s(x~). P = 1 is gold SGS.

--prefilter runs the base-Solver pre-filter of `sgs.sgs_onpolicy_grpo_prefilter` before
iteration 1 (ground truth on targets). --max-solver-steps is honoured as in sgs_onpolicy_grpo.

Usage (4 GPUs; see files/scripts/sgs/sgs_onpolicy_grpo_majority_vote_sorting_qwen3_4b.sbatch):
    python -m sgs.sgs_onpolicy_grpo_majority_vote --mv-ratio 0.5 \
        --dataset files/data/sorting/sorting_1000.jsonl --out-dir runs/sgs_mv --n-gpus 4
"""

import argparse
from collections import Counter

import numpy as np
import ray

from sgs.common import ray_runtime_env
from sgs.sgs_grpo import (GRPORunner, batch_ids, conjecture, parse_args, reward_and_update_conj,
                          solver_grpo_update, target_metrics)
from sgs.sgs_onpolicy_grpo import verify
from sgs.sgs_onpolicy_grpo_prefilter import prefilter
from sgs.sgs_simple import phase, response_stats
from sgs.tasks import TASKS, Sorting


def majority_vote(texts, k, ratio, task=Sorting):
    """Majority-vote reward per rollout (row j is sample j % k of problem j // k).
    Returns (v, agree per problem, index of one majority rollout per problem; None if below `ratio`)."""
    v, agree, picks = np.zeros(len(texts)), [], []
    for g in range(len(texts) // k):
        ans = [task.parse(t) for t in texts[g * k:(g + 1) * k]]
        ans = [tuple(a) if isinstance(a, list) else a for a in ans]   # hashable votes
        votes = Counter(a for a in ans if a is not None)
        mode, count = votes.most_common(1)[0] if votes else (None, 0)
        agree.append(count / k)
        if votes and count / k >= ratio:
            v[g * k:(g + 1) * k] = [float(a == mode) for a in ans]
            picks.append(g * k + ans.index(mode))
        else:
            picks.append(None)
    return v, np.array(agree), picks


def simulated_label(texts, problems, k, p, rng, task=Sorting):
    """Simulated-label reward per rollout, same return as `majority_vote`: per problem, the label is gold
    with probability p, else the most common incorrect parsed answer (pick None if there is none)."""
    v, agree, picks = np.zeros(len(texts)), [], []
    for g, problem in enumerate(problems):
        rows = texts[g * k:(g + 1) * k]
        ok = [bool(task.verify(t, problem)) for t in rows]
        if rng.random() < p:
            v[g * k:(g + 1) * k] = ok
            agree.append(sum(ok) / k)
            picks.append(g * k + ok.index(True) if any(ok) else None)
            continue
        ans = [task.parse(t) for t in rows]
        ans = [tuple(a) if isinstance(a, list) else a for a in ans]
        wrong = Counter(a for a, c in zip(ans, ok) if a is not None and not c)
        if not wrong:
            agree.append(0.0)
            picks.append(None)
            continue
        mode, count = wrong.most_common(1)[0]
        v[g * k:(g + 1) * k] = [float(a == mode) for a in ans]
        agree.append(count / k)
        picks.append(g * k + ans.index(mode))
    return v, np.array(agree), picks


def label(texts, problems, args, task, rng_key):
    """`majority_vote`, or `simulated_label` with --label-acc (stateless rng keyed by `rng_key`)."""
    if args.label_acc is None:
        return majority_vote(texts, args.k, args.mv_ratio, task)
    rng = np.random.default_rng([args.seed, *rng_key])
    return simulated_label(texts, problems, args.k, args.label_acc, rng, task)


def sgs_onpolicy_grpo_mv_iteration(t, args, targets, solved, solver, conj, guide, rng, solver_step=None):
    """Run one on-policy SGS-GRPO-MV iteration in place on `solved`. Returns (metrics, samples).

    solver_step (--max-solver-steps, from GRPORunner): called after each optimizer step;
    True = Solver budget spent, so skip the remaining chunks (the Conjecturer still updates)."""
    m, timing = {}, {}
    task = TASKS[args.task]
    if args.prefilter and t == 1:
        m.update(prefilter(t, args, targets, solved, solver))

    # --- steps 1-2: batch B, conjectures -------------------------------------
    ids, unsolved, todo = batch_ids(args, targets, solved, rng)
    conj_rollouts, conjs = conjecture(t, args, targets, ids, todo, conj, timing)
    synth = [c for c in conjs if c["problem"] is not None]

    # --- pre-training MV solve rates s(x~) on B_synth with θ_old -------------
    synth_problems = [c["problem"] for c in synth]
    synth_rates = np.zeros(0)
    if synth:
        with phase(t, "synth_eval", timing,
                   f"{len(synth)} problems x {args.k} = {len(synth) * args.k} rollouts"):
            _, texts = solver.generate([task.solver_messages(p) for p in synth_problems],
                                       n=args.k, step=t)
        v_mv, agree, picks = label(texts, synth_problems, args, task, (t, 0))
        synth_rates = v_mv.reshape(len(synth), args.k).mean(axis=1)
        passed = [i is not None for i in picks]
        for c, a, i in zip(synth, agree, picks):
            c["mv_agree"], c["mv_label"] = float(a), None if i is None else task.parse(texts[i])
        m["synth/mv_pass_frac"] = float(np.mean(passed))
        m["synth/mv_agree_mean"] = float(agree.mean())
        m["synth/mv_label_acc"] = (float(np.mean([task.verify(texts[i], p) for i, p in
                                                  zip(picks, synth_problems) if i is not None]))
                                   if any(passed) else 0.0)
        m["synth/gt_solve_rate"] = float(verify(texts, synth_problems, args.k, task).mean())

    # --- steps 3 + 6: on-policy Solver GRPO, one optimizer step per chunk ----
    problems = [targets[i] for i in ids] + [c["problem"] for c in synth]
    k, M = args.k, args.mini_batch_size
    order = list(range(len(problems)))
    rng.shuffle(order)
    chunks = [order[s:s + M] for s in range(0, len(order) - M + 1, M)]   # drop_last
    if args.reset_optimizer:
        solver.reset_optimizer()
    rates = np.zeros(len(problems))
    trained = np.zeros(len(problems), dtype=bool)
    chunk_metrics, lens, clips, examples = [], [], [], []
    n_correct = 0
    for c_idx, chunk in enumerate(chunks):
        chunk_problems = [problems[p] for p in chunk]
        with phase(t, "solver_gen", timing, f"chunk {c_idx + 1}/{len(chunks)}: "
                   f"{len(chunk)} problems x {k} = {len(chunk) * k} rollouts"):
            rollouts, texts = solver.generate([task.solver_messages(p) for p in chunk_problems],
                                              n=k, step=t)
        is_synth = np.repeat([p >= len(ids) for p in chunk], k)
        v = np.where(is_synth, label(texts, chunk_problems, args, task, (t, 1 + c_idx))[0],
                     verify(texts, chunk_problems, k, task))
        rates[chunk] = v.reshape(len(chunk), k).mean(axis=1)
        trained[chunk] = True
        n_correct += int(v.sum())
        chunk_metrics.append(solver_grpo_update(t, args, solver, guide, rollouts, v, timing))
        ln, cl = response_stats(rollouts)
        lens.append(ln)
        clips.append(cl)
        examples.append({"problem": chunk_problems[0], "completion": texts[0], "correct": bool(v[0])})
        if solver_step is not None and solver_step(t):
            break
    for pos, i in enumerate(ids):
        if trained[pos]:
            solved[i] = solved[i] or bool(rates[pos] > 0)
    keys = {key for cm in chunk_metrics for key in cm}
    m.update({key: float(np.mean([cm[key] for cm in chunk_metrics if key in cm])) for key in keys})
    m["solver/n_opt_steps"] = int(sum(cm["solver/n_opt_steps"] for cm in chunk_metrics))
    m["solver/n_chunks"] = len(chunk_metrics)   # < len(chunks) if the step budget ran out
    m["solver/n_dropped_problems"] = int(len(problems) - trained.sum())
    m["solver/n_train_rollouts"] = int(trained.sum()) * k
    m["solver/n_train_correct"] = n_correct
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = (
        float(np.mean(lens)) if lens else 0.0, float(np.mean(clips)) if clips else 0.0)

    synth_trained = trained[len(ids):]
    m["synth/mean_solve_rate_train"] = (float(rates[len(ids):][synth_trained].mean())
                                        if synth_trained.any() else 0.0)

    # --- steps 4, 5, 7: Guide, rewards, Conjecturer --------------------------
    m.update(reward_and_update_conj(t, args, conjs, synth, synth_rates, conj_rollouts, conj,
                                    guide, rng, timing))

    # --- metrics -------------------------------------------------------------
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    # Targets dropped this iteration have no rollouts: report over trained ones only.
    tids = [i for pos, i in enumerate(ids) if trained[pos]]
    tset = set(tids)
    m.update(target_metrics(tids, [i for i in unsolved if i in tset],
                            rates[:len(ids)][trained[:len(ids)]], solved))
    return m, {"conjectures": conjs, "solver_examples": examples[::max(1, len(examples) // 8)]}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--mv-ratio", type=float,
                    help="min share of the k rollouts that must agree for a synthetic problem "
                         "to get any reward")
    ap.add_argument("--label-acc", type=float,
                    help="simulated label accuracy instead of MV: label gold with this probability, "
                         "else the most common wrong rollout answer")
    ap.add_argument("--prefilter", action="store_true",
                    help="base-Solver pre-filter before iteration 1 (sgs.sgs_onpolicy_grpo_prefilter)")
    mv, rest = ap.parse_known_args()
    args = parse_args(rest)
    args.mv_ratio, args.label_acc, args.prefilter = mv.mv_ratio, mv.label_acc, mv.prefilter
    assert (args.mv_ratio is None) != (args.label_acc is None), "give exactly one of --mv-ratio, --label-acc"
    assert not (args.prefilter and args.all_targets), "--all-targets conjectures for every target; pre-filter is moot"
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, sgs_onpolicy_grpo_mv_iteration))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference
    # (`sgs.sgs_onpolicy_grpo_majority_vote.X`) instead of by value from `__main__`.
    from sgs import sgs_onpolicy_grpo_majority_vote
    sgs_onpolicy_grpo_majority_vote.main()
