"""Synth-only MV × conf SGS-GRPO with separate Conjecturer and Solver blocks and an agreement band.

Each iteration (any --task; conf as in `sgs.sgs_onpolicy_grpo_mv_calib`):

  Block A (Conjecturer): conjectures -> k Solver rollouts each -> plurality agreement a(x~)
      and bin confidence c(x~). Problems with a outside --agree-band [LO, HI] get R_synth = 0;
      the rest get s(x~) = c * a -> R_solve x R_guide as usual. Conjecturer update.
  Block B (Solver): fresh conjectures from the updated Conjecturer for the same targets ->
      k rollouts each to measure a; keep problems with a in the band -> on-policy Solver GRPO,
      one optimizer step per --mini-batch-size chunk (fresh rollouts per chunk),
      A_j = c(x~) * GRPO_adv(1[answer_j == mode]).

Targets get no Solver rollouts (synth only); `solved` stays frozen after the pre-filter.
The optimizer is always reset (Conjecturer and Solver) every iteration.

Usage: see files/scripts/sgs_steps_match/sgs_onpolicy_grpo_mv_split_qwen3_4b.sbatch
"""

import argparse

import numpy as np
import ray

from sgs.common import ray_runtime_env
from sgs.sgs_grpo import (GRPORunner, batch_ids, conjecture, parse_args, reward_and_update_conj,
                          solver_grpo_update, target_metrics)
from sgs.sgs_onpolicy_grpo_majority_vote import majority_vote
from sgs.sgs_onpolicy_grpo_mv_calib import CALIB, calibrate, confidence
from sgs.sgs_onpolicy_grpo_prefilter import prefilter
from sgs.sgs_simple import phase, response_stats
from sgs.tasks import TASKS


def in_band(agree, band):
    lo, hi = band
    return (agree >= lo - 1e-9) & (agree <= hi + 1e-9)


def measure(t, args, synth, solver, timing, tag):
    """k Solver rollouts on each synthetic problem: (agreement, conf) per problem."""
    task = TASKS[args.task]
    problems = [c["problem"] for c in synth]
    if not problems:
        return np.zeros(0), np.zeros(0)
    with phase(t, tag, timing, f"{len(problems)} problems x {args.k} = {len(problems) * args.k} rollouts"):
        _, texts = solver.generate([task.solver_messages(p) for p in problems], n=args.k, step=t)
    _, agree, _ = majority_vote(texts, args.k, 0.0, task)
    conf = np.array([confidence(p, task) for p in problems])
    return agree, conf


def sgs_onpolicy_grpo_mv_split_iteration(t, args, targets, solved, solver, conj, guide, rng,
                                         solver_step=None):
    """One iteration: Conjecturer block, then Solver block. Returns (metrics, samples)."""
    m, timing = {}, {}
    task = TASKS[args.task]
    if args.prefilter and t == 1:
        m.update(prefilter(t, args, targets, solved, solver))   # decides which targets get conjectures
    if CALIB["conf"] is None:   # first calibration, before any Solver update
        CALIB["problems"] = task.load(args.calib_dataset)
        calibrate(t, args, solver, timing)
    ids, unsolved, todo = batch_ids(args, targets, solved, rng)

    # --- Block A: Conjecturer ------------------------------------------------
    conj_rollouts, conjs = conjecture(t, args, targets, ids, todo, conj, timing)
    synth = [c for c in conjs if c["problem"] is not None]
    agree, conf = measure(t, args, synth, solver, timing, "synth_eval_conj")
    keep = in_band(agree, args.agree_band)
    for c, a, cf in zip(synth, agree, conf):
        c["mv_agree"], c["mv_conf"] = float(a), float(cf)
    synth_in = [c for c, k_ in zip(synth, keep) if k_]   # out of band: never kept, no Conjecturer update
    m.update(reward_and_update_conj(t, args, conjs, synth_in, (conf * agree)[keep], conj_rollouts,
                                    conj, guide, rng, timing))
    m["conj_block/n_in_band"] = int(keep.sum())
    m["conj_block/frac_in_band"] = float(keep.mean()) if synth else 0.0
    m["conj_block/mv_agree_mean"] = float(agree.mean()) if synth else 0.0
    m["conj_block/mv_conf_mean"] = float(conf.mean()) if synth else 0.0

    # --- Block B: Solver, on fresh conjectures from the updated Conjecturer ---
    _, conjs_b = conjecture(t, args, targets, ids, todo, conj, timing)
    synth_b = [c for c in conjs_b if c["problem"] is not None]
    agree_b, conf_b = measure(t, args, synth_b, solver, timing, "synth_eval_solver")
    keep_b = in_band(agree_b, args.agree_band)
    for c, a, cf in zip(synth_b, agree_b, conf_b):
        c["mv_agree"], c["mv_conf"] = float(a), float(cf)
    problems = [c["problem"] for c, k_ in zip(synth_b, keep_b) if k_]
    m["solver_block/n_synth"] = len(synth_b)
    m["solver_block/n_in_band"] = len(problems)
    m["solver_block/frac_in_band"] = float(keep_b.mean()) if synth_b else 0.0
    m["solver_block/mv_agree_mean"] = float(agree_b.mean()) if synth_b else 0.0

    k, M = args.k, args.mini_batch_size
    order = list(range(len(problems)))
    rng.shuffle(order)
    chunks = [order[s:s + M] for s in range(0, len(order) - M + 1, M)]   # drop_last
    solver.reset_optimizer()
    chunk_metrics, lens, clips, examples = [], [], [], []
    n_correct = n_trained = 0
    for c_idx, chunk in enumerate(chunks):   # fresh on-policy rollouts per chunk
        ps = [problems[i] for i in chunk]
        with phase(t, "solver_gen", timing, f"chunk {c_idx + 1}/{len(chunks)}: "
                   f"{len(ps)} problems x {k} = {len(ps) * k} rollouts"):
            rollouts, texts = solver.generate([task.solver_messages(p) for p in ps], n=k, step=t)
        v = majority_vote(texts, k, 0.0, task)[0]
        scale = np.repeat([confidence(p, task) for p in ps], k)
        chunk_metrics.append(solver_grpo_update(t, args, solver, guide, rollouts, v, timing,
                                                adv_scale=scale))
        ln, cl = response_stats(rollouts)
        lens.append(ln)
        clips.append(cl)
        n_correct += int(v.sum())
        n_trained += len(ps)
        examples.append({"problem": ps[0], "completion": texts[0], "mv_agree_reward": bool(v[0]),
                         "correct": task.verify(texts[0], ps[0])})
        CALIB["steps"] += 1
        if CALIB["steps"] % args.calib_every == 0:
            calibrate(t, args, solver, timing)   # Solver moved: refresh conf
        if solver_step is not None and solver_step(t):
            break

    keys = {key for cm in chunk_metrics for key in cm}
    m.update({key: float(np.mean([cm[key] for cm in chunk_metrics if key in cm])) for key in keys})
    m["solver/n_opt_steps"] = int(sum(cm["solver/n_opt_steps"] for cm in chunk_metrics))
    m["solver/n_chunks"] = len(chunk_metrics)
    m["solver/n_train_rollouts"] = n_trained * k
    m["solver/n_train_correct"] = n_correct   # rollouts agreeing with their group's plurality
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = (
        float(np.mean(lens)) if lens else 0.0, float(np.mean(clips)) if clips else 0.0)
    m["calib/steps"] = CALIB["steps"]
    m["calib/conf_mean"] = float(np.mean(list(CALIB["conf"].values())))
    m.update({f"calib/conf_L{L}": c for L, c in CALIB["conf"].items()})
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    m.update(target_metrics([], [], np.zeros(0), solved))   # synth only: no target rollouts
    return m, {"conjectures": conjs, "solver_conjectures": conjs_b,
               "solver_examples": examples[::max(1, len(examples) // 8)]}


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
    ap.add_argument("--agree-band", type=float, nargs=2, default=(0.25, 0.75), metavar=("LO", "HI"),
                    help="keep synthetic problems with LO <= plurality agreement <= HI (inclusive)")
    cal, rest = ap.parse_known_args()
    args = parse_args(rest)
    args.calib_dataset, args.calib_every, args.calib_k = cal.calib_dataset, cal.calib_every, cal.calib_k
    args.prefilter, args.agree_band = cal.prefilter, tuple(cal.agree_band)
    args.reset_optimizer = True   # always reset (Conjecturer + Solver) every iteration
    assert not (args.prefilter and args.all_targets), "--all-targets conjectures for every target; pre-filter is moot"
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, sgs_onpolicy_grpo_mv_split_iteration))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference.
    from sgs import sgs_onpolicy_grpo_mv_split
    sgs_onpolicy_grpo_mv_split.main()
