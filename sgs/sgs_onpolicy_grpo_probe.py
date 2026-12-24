"""On-policy SGS-GRPO with a verifier-probe reward on synthetic problems (any --task; Solver synth-only).

Like `sgs.sgs_onpolicy_grpo_mv_calib --synth-only`, but synthetic problems x~ are scored by a linear
probe on the current Solver's hidden states instead of calibration-weighted majority vote:

    feature(rollout) = current Solver's last-layer (post final norm) hidden state at the last token
                       of prompt + completion (Policy.last_hidden, live FSDP weights)
    probe            = StandardScaler + LogisticRegression, fit on k Solver rollouts per problem of the
                       labelled --probe-dataset (labels task.verify); refit every --probe-every Solver steps
    Solver: v_j = p_j = probe p(correct | rollout_j), plain GRPO advantages (no adv_scale)
    Conj:   s(x~) = mean of p over the k synth_eval rollouts (θ_old)

The Solver trains on synthetic problems only (targets get no rollouts). Ground truth on synthetic
problems is used for logging only (synth/gt_solve_rate, synth/probe_auroc, solver/probe_auroc).
Each fit is appended to <out_dir>/probe.jsonl.

Usage (see files/scripts/sgs_steps_match/sgs_onpolicy_grpo_prefilter_rsolve_qwen3_4b.sbatch):
    python -m sgs.sgs_onpolicy_grpo_probe --prefilter \
        --probe-dataset data/sorting/sorting_calib_160_step8_seed2.jsonl \
        --dataset data/sorting/sorting_1000_L128.jsonl --out-dir runs/sgs_probe --n-gpus 2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import ray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sgs.common import ray_runtime_env
from sgs.sgs_grpo import (GRPORunner, batch_ids, conjecture, parse_args, reward_and_update_conj,
                          solver_grpo_update, target_metrics)
from sgs.sgs_onpolicy_grpo import verify
from sgs.sgs_onpolicy_grpo_prefilter import prefilter
from sgs.sgs_simple import phase, response_stats
from sgs.tasks import TASKS

# Persists across iterations inside the GRPORunner actor.
PROBE = {"problems": None, "probe": None, "steps": 0, "train_auroc": None}   # steps = Solver chunks so far


def auroc(y, p):
    return float(roc_auc_score(y, p)) if 0 < np.mean(y) < 1 else float("nan")


def fit_probe(t, args, solver, timing):
    """Refit the probe on current-Solver rollouts of the labelled set; append to probe.jsonl."""
    task, calib, k = TASKS[args.task], PROBE["problems"], args.k
    with phase(t, "probe_fit", timing, f"{len(calib)} problems x {k} = {len(calib) * k} rollouts"):
        rollouts, texts = solver.generate([task.solver_messages(p) for p in calib], n=k, step=t)
        X, y = solver.last_hidden(rollouts), verify(texts, calib, k, task)
        assert 0 < y.mean() < 1, f"probe refit needs both classes; frac correct = {y.mean()}"
        PROBE["probe"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    PROBE["train_auroc"] = auroc(y, PROBE["probe"].predict_proba(X)[:, 1])
    rec = {"iter": t, "step": PROBE["steps"], "frac_correct": float(y.mean()),
           "train_auroc": PROBE["train_auroc"]}
    with open(Path(args.out_dir) / "probe.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[iter {t}] probe fit: " + " ".join(f"{key}={val}" for key, val in rec.items()), flush=True)


def score(solver, rollouts):
    """Probe p(correct) per rollout."""
    return PROBE["probe"].predict_proba(solver.last_hidden(rollouts))[:, 1]


def sgs_onpolicy_grpo_probe_iteration(t, args, targets, solved, solver, conj, guide, rng,
                                      solver_step=None):
    """Run one on-policy SGS-GRPO-probe iteration in place on `solved`. Returns (metrics, samples).

    solver_step (--max-solver-steps, from GRPORunner): called after each optimizer step;
    True = Solver budget spent, so skip the remaining chunks (the Conjecturer still updates)."""
    m, timing = {}, {}
    task = TASKS[args.task]
    if args.prefilter and t == 1:
        m.update(prefilter(t, args, targets, solved, solver))
    if PROBE["probe"] is None:   # first fit, before any Solver update
        PROBE["problems"] = task.load(args.probe_dataset)
        fit_probe(t, args, solver, timing)

    # --- steps 1-2: batch B, conjectures -------------------------------------
    ids, unsolved, todo = batch_ids(args, targets, solved, rng)
    conj_rollouts, conjs = conjecture(t, args, targets, ids, todo, conj, timing)
    synth = [c for c in conjs if c["problem"] is not None]

    # --- pre-training s(x~) = mean probe p on B_synth with θ_old -------------
    synth_problems = [c["problem"] for c in synth]
    synth_rates = np.zeros(0)
    if synth:
        with phase(t, "synth_eval", timing,
                   f"{len(synth)} problems x {args.k} = {len(synth) * args.k} rollouts"):
            rollouts, texts = solver.generate([task.solver_messages(p) for p in synth_problems],
                                              n=args.k, step=t)
            p = score(solver, rollouts)
        synth_rates = p.reshape(len(synth), args.k).mean(axis=1)
        for c, r in zip(synth, synth_rates):
            c["probe_p"] = float(r)
        gt = verify(texts, synth_problems, args.k, task)
        m["synth/probe_p_mean"] = float(p.mean())
        m["synth/gt_solve_rate"] = float(gt.mean())
        m["synth/probe_auroc"] = auroc(gt, p)

    # --- steps 3 + 6: on-policy Solver GRPO on B_synth, one optimizer step per chunk
    problems = [targets[i] for i in ids] + synth_problems
    k, M = args.k, args.mini_batch_size
    order = list(range(len(ids), len(problems)))   # synthetic only: targets get no rollouts
    rng.shuffle(order)
    chunks = [order[s:s + M] for s in range(0, len(order) - M + 1, M)]   # drop_last
    if args.reset_optimizer:
        solver.reset_optimizer()
    rates = np.zeros(len(problems))
    trained = np.zeros(len(problems), dtype=bool)
    chunk_metrics, lens, clips, examples, chunk_aurocs = [], [], [], [], []
    n_correct = 0
    for c_idx, chunk in enumerate(chunks):
        chunk_problems = [problems[p] for p in chunk]
        with phase(t, "solver_gen", timing, f"chunk {c_idx + 1}/{len(chunks)}: "
                   f"{len(chunk)} problems x {k} = {len(chunk) * k} rollouts"):
            rollouts, texts = solver.generate([task.solver_messages(p) for p in chunk_problems],
                                              n=k, step=t)
        with phase(t, "probe_score", timing, f"{len(chunk) * k} rollouts"):
            v = score(solver, rollouts)
        gt = verify(texts, chunk_problems, k, task)   # logging only
        rates[chunk] = v.reshape(len(chunk), k).mean(axis=1)
        trained[chunk] = True
        n_correct += int(gt.sum())
        chunk_aurocs.append(auroc(gt, v))
        chunk_metrics.append(solver_grpo_update(t, args, solver, guide, rollouts, v, timing))
        ln, cl = response_stats(rollouts)
        lens.append(ln)
        clips.append(cl)
        examples.append({"problem": chunk_problems[0], "completion": texts[0], "correct": bool(gt[0]),
                         "probe_p": float(v[0])})
        PROBE["steps"] += 1
        if PROBE["steps"] % args.probe_every == 0:
            fit_probe(t, args, solver, timing)   # Solver moved: refit the probe
        if solver_step is not None and solver_step(t):
            break
    keys = {key for cm in chunk_metrics for key in cm}
    m.update({key: float(np.mean([cm[key] for cm in chunk_metrics if key in cm])) for key in keys})
    m["solver/n_opt_steps"] = int(sum(cm["solver/n_opt_steps"] for cm in chunk_metrics))
    m["solver/n_chunks"] = len(chunk_metrics)   # < len(chunks) if the step budget ran out
    m["solver/n_dropped_problems"] = int(len(synth_problems) - trained.sum())
    m["solver/n_train_rollouts"] = int(trained.sum()) * k
    m["solver/n_train_correct"] = n_correct
    m["solver/probe_auroc"] = float(np.nanmean(chunk_aurocs)) if chunk_aurocs else float("nan")
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = (
        float(np.mean(lens)) if lens else 0.0, float(np.mean(clips)) if clips else 0.0)

    synth_trained = trained[len(ids):]
    m["synth/mean_solve_rate_train"] = (float(rates[len(ids):][synth_trained].mean())
                                        if synth_trained.any() else 0.0)

    # --- steps 4, 5, 7: Guide, rewards, Conjecturer --------------------------
    m.update(reward_and_update_conj(t, args, conjs, synth, synth_rates, conj_rollouts, conj,
                                    guide, rng, timing))

    # --- metrics -------------------------------------------------------------
    m["probe/steps"] = PROBE["steps"]
    m["probe/train_auroc"] = PROBE["train_auroc"]
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    # Targets get no rollouts (synthetic-only Solver): report over trained ones (none) as mv_calib.
    tids = [i for pos, i in enumerate(ids) if trained[pos]]
    tset = set(tids)
    m.update(target_metrics(tids, [i for i in unsolved if i in tset],
                            rates[:len(ids)][trained[:len(ids)]], solved))
    return m, {"conjectures": conjs, "solver_examples": examples[::max(1, len(examples) // 8)]}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--probe-dataset", default="data/sorting/sorting_calib_160_step8_seed2.jsonl",
                    help="labelled set the probe is fit on (jsonl, task.load format)")
    ap.add_argument("--probe-every", type=int, default=10, help="refit the probe every N Solver steps")
    ap.add_argument("--prefilter", action="store_true",
                    help="base-Solver pre-filter before iteration 1 (sgs.sgs_onpolicy_grpo_prefilter)")
    pr, rest = ap.parse_known_args()
    args = parse_args(rest)
    args.probe_dataset, args.probe_every, args.prefilter = pr.probe_dataset, pr.probe_every, pr.prefilter
    assert not (args.prefilter and args.all_targets), "--all-targets conjectures for every target; pre-filter is moot"
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, sgs_onpolicy_grpo_probe_iteration))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference
    # (`sgs.sgs_onpolicy_grpo_probe.X`) instead of by value from `__main__`.
    from sgs import sgs_onpolicy_grpo_probe
    sgs_onpolicy_grpo_probe.main()
