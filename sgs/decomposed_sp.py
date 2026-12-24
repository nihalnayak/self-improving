"""Decomposed Self-Play (DSP) on sorting: the Solver writes its own easier tasks per difficulty bin, picked by
calibration every --round-steps Solver steps, deduplicated; GRPO or REINFORCE½ Solver, no optimizer reset.

Setup: the targets (e.g. 1000 unsolved L128 lists) are shuffled and split into one equal group D_L per
calibration level L (sorting_calib_160_step8: L = 8, 16, ..., 128). seen = targets ∪ val ∪ calibration lists.
Each round (one GRPORunner iteration):
    p_L = current Solver pass@1 on the calibration set at level L, w_L ∝ p_L (1 - p_L)   (sgs_calib_len.calibrate)
    until the round has made --round-steps Solver steps:
        L_j ~ w, x_j ~ Uniform(D_{L_j}), x~_j = current Solver on the length-L_j calib Conjecturer prompt,
            j = 1..--n-synth; kept iff it parses, has exactly L_j items and is not in seen (then added to
            seen); failures re-drawn (up to 3 passes)
        Solver on the x~ only (gold verifier):
            grpo       on-policy GRPO, one optimizer step per --mini-batch-size problems x k (sgs_calib_len)
            reinforce  REINFORCE½ on correct rollouts with 0 < s <= --solve-rate-max (sgs_simple.solver_reinforce)
No Conjecturer is trained or loaded; the frozen Guide is only the KL reference. Each calibration is appended to
<out_dir>/calib.jsonl.

Usage (2 GPUs; see files/scripts/sgs_steps_match/decomposed_sp_qwen3_4b.sbatch):
    python -m sgs.decomposed_sp --solver grpo --conj-prompt v1 --dataset data/sorting/sorting_1000_L128.jsonl \
        --val-dataset data/sorting/sorting_val_1600_step8.jsonl --out-dir runs/dsp --n-gpus 2 \
        --max-solver-steps 150 --eval-every-steps 10 --mini-batch-size 32
"""

import argparse
import json

import numpy as np
import ray

from sgs.common import ray_runtime_env
from sgs.sgs_calib_len import CALIB_CONJ_PROMPTS, CALIB_STATE, calibrate
from sgs.sgs_onpolicy_grpo import verify
from sgs.sgs_simple import phase, response_stats, solver_reinforce
from sgs.tasks import TASKS, user_msg

# Persists across iterations inside the GRPORunner actor.
DSP_STATE = {"bins": None, "seen": None}


def split_bins(targets, levels, seed):
    """Seeded shuffle of the targets into len(levels) near-equal groups: {level: [targets]}."""
    order = np.random.default_rng(seed).permutation(len(targets))
    return {int(L): [targets[i] for i in part] for L, part in zip(levels, np.array_split(order, len(levels)))}


def generate_bins(t, args, model, bins, seen, w, rng, nrng, timing):
    """--n-synth tasks from `model`: L ~ w, example ~ Uniform(bins[L]); keep parsed, exactly-L, unseen
    tasks (added to `seen`); re-draw failures (up to 3 passes). Returns (records, tasks)."""
    task = TASKS["sorting"]
    conjs, synth = [], []
    for _ in range(3):
        need = args.n_synth - len(synth)
        if need <= 0:
            break
        ns = nrng.choice(w.index, size=need, p=w.values)
        exs = [rng.choice(bins[int(n)]) for n in ns]
        with phase(t, "conj_gen", timing, f"{need} prompts (Solver)"):
            _, texts = model.generate([user_msg(CALIB_CONJ_PROMPTS[args.conj_prompt].format(
                lo=args.lo, hi=args.hi, example_list=str(x), n=int(n))) for n, x in zip(ns, exs)], n=1, step=t)
        for n, x, text in zip(ns, exs, texts):
            _, problem = task.conjecture(text)
            c = {"target": x, "n_req": int(n), "completion": text, "problem": problem,
                 "len_ok": problem is not None and len(problem) == n}
            c["dup"] = c["len_ok"] and json.dumps(problem) in seen
            if c["len_ok"] and not c["dup"]:
                seen.add(json.dumps(problem))
                synth.append(problem)
            else:
                c["problem"] = None   # GRPORunner writes only kept tasks to synthetic.jsonl
            conjs.append(c)
    return conjs, synth[:args.n_synth]


def train_grpo(t, args, solver, guide, synth, rng, timing, step):
    """On-policy GRPO, one Solver step per chunk of --mini-batch-size tasks; stops when step() is True.
    Returns (chunk metrics, per-task solve rates of trained tasks, rollouts list)."""
    from sgs.sgs_grpo import solver_grpo_update
    task, k, M = TASKS["sorting"], args.k, args.mini_batch_size
    order = list(range(len(synth)))
    rng.shuffle(order)
    out, rates, rolls = [], [], []
    for chunk in [order[s:s + M] for s in range(0, len(order) - M + 1, M)]:   # drop_last
        problems = [synth[p] for p in chunk]
        with phase(t, "solver_gen", timing, f"{len(chunk)} problems x {k} = {len(chunk) * k} rollouts"):
            rollouts, texts = solver.generate([task.solver_messages(p) for p in problems], n=k, step=t)
        v = verify(texts, problems, k, task)
        rates += v.reshape(len(chunk), k).mean(axis=1).tolist()
        out.append(solver_grpo_update(t, args, solver, guide, rollouts, v, timing))
        rolls.append(rollouts)
        if step():
            break
    return out, rates, rolls


def train_reinforce(t, args, solver, synth, rng, timing, step):
    """REINFORCE½ on k rollouts per task (sgs_simple.solver_reinforce); stops when step() is True."""
    task, k = TASKS["sorting"], args.k
    with phase(t, "solver_gen", timing, f"{len(synth)} problems x {k} = {len(synth) * k} rollouts"):
        rollouts, texts = solver.generate([task.solver_messages(p) for p in synth], n=k, step=t)
    v = verify(texts, synth, k, task)
    rates = v.reshape(len(synth), k).mean(axis=1)
    m = solver_reinforce(t, args, solver, rollouts, v, rates, rng, timing, lambda _t: step())
    return [m], rates.tolist(), [rollouts]


def dsp_iteration(t, args, targets, solved, solver, conj, guide, rng, solver_step=None):
    """One round: calibrate, then Solver-written tasks + Solver updates until --round-steps steps.
    Returns (metrics, samples). solver_step: GRPORunner's per-step hook (True = budget spent)."""
    m, timing = {}, {}
    task = TASKS["sorting"]
    if CALIB_STATE["problems"] is None:
        CALIB_STATE["problems"] = task.load(args.calib_dataset)
        levels = sorted({task.level(p) for p in CALIB_STATE["problems"]})
        DSP_STATE["bins"] = split_bins(targets, levels, args.seed)
        extra = task.load(args.val_dataset) if args.val_dataset else []
        DSP_STATE["seen"] = {json.dumps(p) for p in targets + extra + CALIB_STATE["problems"]}
    pass1, w = calibrate(t, args, solver, timing)
    nrng = np.random.default_rng(args.seed * 1000 + t)

    n_round, spent = 0, False

    def step():
        nonlocal n_round, spent
        n_round += 1
        CALIB_STATE["steps"] += 1
        spent = solver_step is not None and solver_step(t)
        return spent or n_round >= args.round_steps

    conjs, synth, chunk_metrics, rates, rolls = [], [], [], [], []
    n_gen = 0
    while not spent and n_round < args.round_steps:
        c, s = generate_bins(t, args, solver, DSP_STATE["bins"], DSP_STATE["seen"], w, rng, nrng, timing)
        conjs, synth, n_gen = conjs + c, synth + s, n_gen + 1
        before = n_round
        if args.solver == "grpo":
            cm, r, ro = train_grpo(t, args, solver, guide, s, rng, timing, step)
        else:
            cm, r, ro = train_reinforce(t, args, solver, s, rng, timing, step)
        chunk_metrics, rates, rolls = chunk_metrics + cm, rates + r, rolls + ro
        if n_round == before and n_gen >= 5:   # no trainable signal in 5 batches: end the round
            print(f"[iter {t}] no Solver step from {n_gen} batches; recalibrating", flush=True)
            break

    keys = {key for cm in chunk_metrics for key in cm if key != "solver/n_opt_steps"}
    m.update({key: float(np.mean([cm[key] for cm in chunk_metrics if key in cm])) for key in keys})
    m["solver/n_opt_steps"] = int(sum(cm.get("solver/n_opt_steps", 0) for cm in chunk_metrics))
    m["dsp/round_steps"], m["dsp/n_gen_batches"] = n_round, n_gen
    stats = [response_stats(r) for r in rolls]
    m["solver/response_len_mean"] = float(np.mean([s[0] for s in stats])) if stats else 0.0
    m["solver/response_clip_frac"] = float(np.mean([s[1] for s in stats])) if stats else 0.0
    n = max(1, len(conjs))
    m.update({
        "synth/n_generated": len(conjs),
        "synth/n_kept": len(synth),
        "synth/len_match": float(np.mean([c["len_ok"] for c in conjs])) if conjs else 0.0,
        "synth/dup_frac": sum(c["dup"] for c in conjs) / n,
        "synth/mean_len": float(np.mean([len(p) for p in synth])) if synth else 0.0,
        "synth/mean_n_req": float(np.mean([c["n_req"] for c in conjs])) if conjs else 0.0,
        "synth/mean_solve_rate": float(np.mean(rates)) if rates else 0.0,
        "synth/frac_s0": float(np.mean(np.array(rates) == 0)) if rates else 0.0,
        "synth/frac_s1": float(np.mean(np.array(rates) == 1)) if rates else 0.0,
        "dsp/n_seen": len(DSP_STATE["seen"]),
        "calib/steps": CALIB_STATE["steps"],
    })
    m.update({f"calib/pass1_L{L}": float(p) for L, p in pass1.items()})
    m.update({f"calib/weight_L{L}": float(x) for L, x in w.items()})
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    m["cumulative_solve_rate"] = float(np.mean(solved))   # targets get no rollouts: stays 0
    return m, {"conjectures": conjs, "solver_examples": []}


def build_solver_guide(args):
    """Configs of the --solver's module without the Conjecturer (as sgs_calib_len*)."""
    if args.solver == "grpo":
        from sgs.sgs_grpo import build_configs
    else:
        from sgs.sgs_simple import build_configs
    return {tag: cfg for tag, cfg in build_configs(args).items() if tag != "conj"}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--solver", choices=("grpo", "reinforce"), required=True,
                    help="grpo = on-policy GRPO (sgs_grpo); reinforce = REINFORCE½ / REINFORCE (sgs_simple)")
    ap.add_argument("--calib-dataset", default="data/sorting/sorting_calib_160_step8_seed2.jsonl",
                    help="labelled calibration set (jsonl, `list` per row); its levels are the bins")
    ap.add_argument("--calib-k", type=int, default=8, help="Solver rollouts per calibration problem")
    ap.add_argument("--n-synth", type=int, default=320, help="Solver-written tasks per generation batch")
    ap.add_argument("--round-steps", type=int, default=10, help="Solver steps between calibrations")
    ap.add_argument("--conj-prompt", choices=("v2", "v1"), default="v2", help="calib Conjecturer prompt")
    dsp, rest = ap.parse_known_args()
    if dsp.solver == "grpo":
        from sgs.sgs_grpo import parse_args
    else:
        from sgs.sgs_simple import parse_args
    args = parse_args(rest)
    assert args.task == "sorting", "decomposed_sp is sorting-only (length-conditioned prompt)"
    assert not args.reset_optimizer, "DSP never resets the optimizer"
    for key, val in vars(dsp).items():
        setattr(args, key, val)
    args.len_temp = 1.0   # calibrate(): w ∝ p (1 - p)

    from sgs.sgs_grpo import GRPORunner
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, dsp_iteration, build_solver_guide))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference.
    from sgs import decomposed_sp
    decomposed_sp.main()
