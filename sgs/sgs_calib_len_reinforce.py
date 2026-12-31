"""Simplified Self Play with the SGS REINFORCE½ Solver (sorting or an RG task with a calibration ladder,
sgs/tasks.py): sgs.sgs_simple with the trained Conjecturer
(and Guide review) replaced by sgs.sgs_calib_len's frozen-model problem writer with calibrated list lengths.

Each round (one GRPORunner iteration):
    p_L, w_L ∝ (p_L (1 - p_L))^(1/T)       current Solver's calib pass@1 per length (sgs_calib_len.calibrate)
    x~_1..n  <- frozen init model, lengths ~ w (sgs_calib_len.generate_synth; n = --n-synth)
    k Solver rollouts from θ_old on B ∪ {x~} (B = all targets, or --batch-size), `solved` from B's rates
    Solver   <- correct rollouts of problems with 0 < s <= --solve-rate-max, weight 1 (DAPO overlong),
                gpg loss, one optimizer step per --mini-batch-size rows (sgs_simple.solver_reinforce)

--dedup: drop synthetic problems seen before, as in sgs.sgs_calib_len (sgs_calib_len.dedup_seen).

Usage (2 GPUs; see files/scripts/sgs_steps_match/sgs_calib_len_reinforce_qwen3_4b.sbatch):
    python -m sgs.sgs_calib_len_reinforce --n-synth 1000 --dataset data/sorting/sorting_1000_L128.jsonl \
        --out-dir runs/sgs_calib_len_reinforce --n-gpus 2 --max-solver-steps 150 --eval-every-steps 10 \
        --solve-rate-max 0.5 --mini-batch-size 256 --reset-optimizer
"""

import argparse

import numpy as np
import ray

from sgs.common import ray_runtime_env
from sgs.sgs_calib_len import CALIB_STATE, calibrate, dedup_seen, generate_synth
from sgs.sgs_simple import build_configs, parse_args, phase, response_stats, solver_reinforce
from sgs.tasks import TASKS


def build_solver_guide(args):
    """sgs_simple's configs without the Conjecturer: the frozen Guide writes the synthetic problems."""
    return {tag: cfg for tag, cfg in build_configs(args).items() if tag != "conj"}


def calib_len_reinforce_iteration(t, args, targets, solved, solver, conj, guide, rng, solver_step=None):
    """One round: calibrate, frozen-model problems, REINFORCE½ Solver on B ∪ synth. Returns (metrics, samples)."""
    m, timing = {}, {}
    task, k = TASKS[args.task], args.k
    if CALIB_STATE["problems"] is None:
        CALIB_STATE["problems"] = task.load(args.calib_dataset)
    pass1, w = calibrate(t, args, solver, timing)
    conjs, synth = generate_synth(t, args, targets, guide, rng, w, timing, dedup_seen(args, targets))

    ids = list(range(len(targets)))
    if args.batch_size:
        ids = rng.sample(ids, min(args.batch_size, len(ids)))
    problems = [targets[i] for i in ids] + synth
    with phase(t, "solver_gen", timing, f"{len(problems)} problems x {k} = {len(problems) * k} rollouts"):
        rollouts, texts = solver.generate([task.solver_messages(p) for p in problems], n=k, step=t)
    v = np.array([float(task.verify(texts[j], problems[j // k])) for j in range(len(texts))])
    rates = v.reshape(len(problems), k).mean(axis=1)
    for pos, i in enumerate(ids):
        solved[i] = solved[i] or bool(rates[pos] > 0)
    m.update(solver_reinforce(t, args, solver, rollouts, v, rates, rng, timing, solver_step))
    CALIB_STATE["steps"] += m["solver/n_opt_steps"]

    n_t, synth_rates = len(ids), rates[len(ids):]
    parsed = [c for c in conjs if c["problem"] is not None]
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = response_stats(rollouts)
    m.update({
        "cumulative_solve_rate": float(np.mean(solved)),
        "targets/batch_size": n_t,
        "targets/mean_solve_rate": float(rates[:n_t].mean()) if n_t else 0.0,
        "targets/frac_any_correct": float((rates[:n_t] > 0).mean()) if n_t else 0.0,
        "synth/n_generated": len(conjs),
        "synth/n_dup": sum(c["dup"] for c in conjs),
        "synth/n_problems": len(synth),
        "synth/parse_rate": len(parsed) / max(1, len(conjs)),
        "synth/len_match": float(np.mean([task.level(c["problem"]) == c["n_req"] for c in parsed])) if parsed else 0.0,
        "synth/mean_len": float(np.mean([task.level(p) for p in synth])) if synth else 0.0,
        "synth/mean_solve_rate": float(synth_rates.mean()) if synth else 0.0,
        "synth/frac_s0": float((synth_rates == 0).mean()) if synth else 0.0,
        "synth/frac_s1": float((synth_rates == 1).mean()) if synth else 0.0,
        "calib/steps": CALIB_STATE["steps"],
    })
    m.update({f"calib/pass1_L{L}": float(p) for L, p in pass1.items()})
    m.update({f"calib/weight_L{L}": float(x) for L, x in w.items()})
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    solver_examples = [{"problem": problems[j // k], "completion": texts[j], "correct": bool(v[j])}
                       for j in range(0, len(texts), max(1, len(texts) // 8))]
    return m, {"conjectures": conjs, "solver_examples": solver_examples}


def main():
    from sgs.sgs_grpo import GRPORunner   # sgs_grpo imports sgs_simple

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--calib-dataset", default="data/sorting/sorting_calib_160_step8_seed2.jsonl",
                    help="labelled calibration set (jsonl in --task's format; level = length / ladder cell)")
    ap.add_argument("--calib-k", type=int, default=8, help="Solver rollouts per calibration problem")
    ap.add_argument("--n-synth", type=int, default=1000, help="synthetic problems per round")
    ap.add_argument("--len-temp", type=float, default=1.0,
                    help="temperature T on the length weights (p (1 - p))^(1/T); T > 1 flattens")
    ap.add_argument("--conj-prompt", choices=("v2", "v1"), default="v2", help="calib Conjecturer prompt")
    ap.add_argument("--dedup", action="store_true", help="drop synthetic problems seen before (re-drawn)")
    cal, rest = ap.parse_known_args()
    args = parse_args(rest)
    assert args.task == "sorting" or hasattr(TASKS[args.task], "ssp_messages"), \
        f"needs a level-conditioned prompt: sorting or a task with ssp_messages, not {args.task}"
    args.calib_dataset, args.calib_k, args.n_synth, args.len_temp, args.conj_prompt, args.dedup = (
        cal.calib_dataset, cal.calib_k, cal.n_synth, cal.len_temp, cal.conj_prompt, cal.dedup)
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, calib_len_reinforce_iteration, build_solver_guide))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference.
    from sgs import sgs_calib_len_reinforce
    sgs_calib_len_reinforce.main()
