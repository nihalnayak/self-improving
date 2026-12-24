"""On-policy SGS-GRPO with calibration-weighted majority-vote rewards (any --task).

Like `sgs.sgs_onpolicy_grpo_majority_vote` with plurality vote (no threshold), but each
synthetic problem x~ is weighted by a bin confidence from a labelled calibration set:

    conf[L] = share of calibration problems at level L whose plurality vote over
              --calib-k (default k) Solver rollouts is correct; re-measured every --calib-every Solver steps
    c(x~)   = conf[calibration level closest to level(x~)]   (ties -> harder level)
    Solver: A_j = c(x~) * GRPO_adv(1[answer_j == mode])     (c scales the advantage:
            a reward c * 1[...] cancels in GRPO's std normalisation)
    Conj:   s(x~) = c(x~) * agreement

With --conf-band LO HI, synthetic problems with conf outside (LO, HI) are dropped before any
Solver rollouts (no synth_eval, no Solver training) and get Conjecturer R_synth = 0.
With --synth-only, the Solver trains on synthetic problems only (targets get no rollouts).

Targets keep the ground-truth check. Each calibration is appended to <out_dir>/calib.jsonl.

Usage (4 GPUs; see slurm_scripts/train/sgs_onpolicy_grpo_mv_calib.sbatch):
    python -m sgs.sgs_onpolicy_grpo_mv_calib \
        --calib-dataset data/sorting/sorting_calib_160_step8_seed2.jsonl \
        --dataset data/sorting/sorting_1000_L128.jsonl --out-dir runs/sgs_mv_calib --n-gpus 4
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import ray

from sgs.common import ray_runtime_env
from sgs.sgs_grpo import (GRPORunner, batch_ids, conjecture, parse_args, reward_and_update_conj,
                          solver_grpo_update, target_metrics)
from sgs.sgs_onpolicy_grpo import verify
from sgs.sgs_onpolicy_grpo_majority_vote import majority_vote
from sgs.sgs_onpolicy_grpo_prefilter import prefilter
from sgs.sgs_simple import phase, response_stats
from sgs.tasks import TASKS

# Persists across iterations inside the GRPORunner actor.
CALIB = {"problems": None, "conf": None, "steps": 0}   # steps = Solver chunks so far


def calibrate(t, args, solver, timing):
    """{level: plurality-vote accuracy} of the current Solver on the calibration set;
    stored in CALIB["conf"] and appended to calib.jsonl."""
    task = TASKS[args.task]
    calib, n = CALIB["problems"], args.calib_k or args.k
    with phase(t, "calib", timing, f"{len(calib)} problems x {n} = {len(calib) * n} rollouts"):
        _, texts = solver.generate([task.solver_messages(p) for p in calib], n=n, step=t)
    _, _, picks = majority_vote(texts, n, 0.0, task)
    hits = defaultdict(list)
    for p, i in zip(calib, picks):
        hits[task.level(p)].append(i is not None and task.verify(texts[i], p))
    CALIB["conf"] = {L: float(np.mean(h)) for L, h in sorted(hits.items())}
    with open(Path(args.out_dir) / "calib.jsonl", "a") as f:
        f.write(json.dumps({"iter": t, "step": CALIB["steps"], "conf": CALIB["conf"]}) + "\n")
    print(f"[iter {t}] calib conf: " + " ".join(f"{L}={c:.2f}" for L, c in CALIB["conf"].items()),
          flush=True)


def confidence(p, task):
    """Bin confidence of problem p: conf at the closest calibration level (ties -> harder)."""
    L, conf = task.level(p), CALIB["conf"]
    return conf[min(conf, key=lambda c: (abs(c - L), -c))]


def sgs_onpolicy_grpo_mv_calib_iteration(t, args, targets, solved, solver, conj, guide, rng,
                                         solver_step=None):
    """Run one on-policy SGS-GRPO-MV-Calib iteration in place on `solved`. Returns (metrics, samples).

    solver_step (--max-solver-steps, from GRPORunner): called after each optimizer step;
    True = Solver budget spent, so skip the remaining chunks (the Conjecturer still updates)."""
    m, timing = {}, {}
    task = TASKS[args.task]
    if args.prefilter and t == 1:
        m.update(prefilter(t, args, targets, solved, solver))
    if CALIB["conf"] is None:   # first calibration, before any Solver update
        CALIB["problems"] = task.load(args.calib_dataset)
        calibrate(t, args, solver, timing)

    # --- steps 1-2: batch B, conjectures -------------------------------------
    ids, unsolved, todo = batch_ids(args, targets, solved, rng)
    conj_rollouts, conjs = conjecture(t, args, targets, ids, todo, conj, timing)
    synth = [c for c in conjs if c["problem"] is not None]
    if args.conf_band:   # gate: out-of-band -> no Solver rollouts, R_synth = 0
        lo, hi = args.conf_band
        for c in synth:
            c["mv_conf"] = confidence(c["problem"], task)
        m["synth/n_band_dropped"] = sum(not lo < c["mv_conf"] < hi for c in synth)
        synth = [c for c in synth if lo < c["mv_conf"] < hi]

    # --- pre-training s(x~) = c(x~) * agreement on B_synth with θ_old --------
    synth_problems = [c["problem"] for c in synth]
    synth_rates = np.zeros(0)
    if synth:
        with phase(t, "synth_eval", timing,
                   f"{len(synth)} problems x {args.k} = {len(synth) * args.k} rollouts"):
            _, texts = solver.generate([task.solver_messages(p) for p in synth_problems],
                                       n=args.k, step=t)
        v_mv, agree, picks = majority_vote(texts, args.k, 0.0, task)
        conf = np.array([confidence(p, task) for p in synth_problems])
        synth_rates = conf * v_mv.reshape(len(synth), args.k).mean(axis=1)
        for c, a, cf, i in zip(synth, agree, conf, picks):
            c["mv_agree"], c["mv_conf"] = float(a), float(cf)
            c["mv_label"] = None if i is None else task.parse(texts[i])
        labelled = [(i, p) for i, p in zip(picks, synth_problems) if i is not None]
        m["synth/mv_conf_mean"] = float(conf.mean())
        m["synth/mv_agree_mean"] = float(agree.mean())
        m["synth/mv_label_acc"] = (float(np.mean([task.verify(texts[i], p) for i, p in labelled]))
                                   if labelled else 0.0)
        m["synth/gt_solve_rate"] = float(verify(texts, synth_problems, args.k, task).mean())

    # --- steps 3 + 6: on-policy Solver GRPO, one optimizer step per chunk ----
    problems = [targets[i] for i in ids] + synth_problems
    k, M = args.k, args.mini_batch_size
    order = list(range(len(problems)))
    if args.synth_only:   # Solver trains on synthetic problems only; targets get no rollouts
        order = order[len(ids):]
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
        synth_mask = [p >= len(ids) for p in chunk]
        v = np.where(np.repeat(synth_mask, k), majority_vote(texts, k, 0.0, task)[0],
                     verify(texts, chunk_problems, k, task))
        scale = np.repeat([confidence(q, task) if s else 1.0
                           for q, s in zip(chunk_problems, synth_mask)], k)
        rates[chunk] = (v * scale).reshape(len(chunk), k).mean(axis=1)
        trained[chunk] = True
        n_correct += int(v.sum())
        chunk_metrics.append(solver_grpo_update(t, args, solver, guide, rollouts, v, timing,
                                                adv_scale=scale))
        ln, cl = response_stats(rollouts)
        lens.append(ln)
        clips.append(cl)
        examples.append({"problem": chunk_problems[0], "completion": texts[0], "correct": bool(v[0])})
        CALIB["steps"] += 1
        if CALIB["steps"] % args.calib_every == 0:
            calibrate(t, args, solver, timing)   # Solver moved: refresh conf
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
    m["calib/steps"] = CALIB["steps"]
    m["calib/conf_mean"] = float(np.mean(list(CALIB["conf"].values())))
    m.update({f"calib/conf_L{L}": c for L, c in CALIB["conf"].items()})
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    # Targets dropped this iteration have no rollouts: report over trained ones only.
    tids = [i for pos, i in enumerate(ids) if trained[pos]]
    tset = set(tids)
    m.update(target_metrics(tids, [i for i in unsolved if i in tset],
                            rates[:len(ids)][trained[:len(ids)]], solved))
    return m, {"conjectures": conjs, "solver_examples": examples[::max(1, len(examples) // 8)]}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--calib-dataset", default="data/sorting/sorting_calib_160_step8_seed2.jsonl",
                    help="labelled calibration set (jsonl, task.load format)")
    ap.add_argument("--calib-every", type=int, default=5,
                    help="re-measure bin confidence every N Solver steps")
    ap.add_argument("--calib-k", type=int, default=None,
                    help="Solver rollouts per calibration problem (default: --k)")
    ap.add_argument("--prefilter", action="store_true",
                    help="base-Solver pre-filter before iteration 1 (sgs.sgs_onpolicy_grpo_prefilter)")
    ap.add_argument("--conf-band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="keep only synthetic problems with LO < conf < HI (exclusive)")
    ap.add_argument("--synth-only", action="store_true",
                    help="train the Solver on synthetic problems only (no target problems)")
    cal, rest = ap.parse_known_args()
    args = parse_args(rest)
    args.calib_dataset, args.calib_every, args.prefilter = cal.calib_dataset, cal.calib_every, cal.prefilter
    args.conf_band, args.synth_only, args.calib_k = cal.conf_band, cal.synth_only, cal.calib_k
    assert not (args.prefilter and args.all_targets), "--all-targets conjectures for every target; pre-filter is moot"
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, sgs_onpolicy_grpo_mv_calib_iteration))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference
    # (`sgs.sgs_onpolicy_grpo_mv_calib.X`) instead of by value from `__main__`.
    from sgs import sgs_onpolicy_grpo_mv_calib
    sgs_onpolicy_grpo_mv_calib.main()
