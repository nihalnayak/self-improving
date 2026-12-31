"""Solver-only SGS: on-policy GRPO on synthetic problems from the frozen init model, with difficulty levels
(sorting: list lengths; RG tasks: ladder cells) drawn from the current Solver's calibration pass@1.

Each round (one GRPORunner iteration):
    p_L   = pass@1 of the current Solver at calibration level L (--calib-k rollouts per problem)
    w_L  ∝ (p_L (1 - p_L))^(1/T)                         (--len-temp T; T > 1 flattens; all 0 -> uniform)
    N_j  ~ w, example x_j ~ uniform over the training targets      j = 1..--n-synth
    x~_j = frozen init model on the `calib` Conjecturer prompt of analysis.sort_conj_prompt_compare
           (a list of exactly N_j integers, example x_j); RG tasks (sgs/tasks.py `ladder`): the task's
           Conjecturer prompt with the explicit cell-N_j sentence, task.ssp_messages(x_j, N_j);
           unparsable ones are re-drawn (up to 3 passes)
    Solver: on-policy GRPO on the x~ only (gold verifier), one optimizer step per --mini-batch-size problems,
            as in sgs.sgs_onpolicy_grpo; optimizer reset per round with --reset-optimizer

--dedup: drop synthetic problems already in seen = targets ∪ val ∪ calibration ∪ earlier synthetic problems
(kept across rounds, as in sgs.decomposed_sp); duplicates are re-drawn with the unparsable ones.

No Conjecturer is trained or loaded: the frozen Guide (the init model, also the KL reference) writes the
problems; it is never prompted as a Guide. Targets only serve as prompt examples and for eval. Each
calibration is appended to <out_dir>/calib.jsonl.

Usage (2 GPUs; see files/scripts/sgs_steps_match/sgs_calib_len_qwen3_4b.sbatch):
    python -m sgs.sgs_calib_len --n-synth 320 --dataset data/sorting/sorting_1000_L128.jsonl \
        --out-dir runs/sgs_calib_len --n-gpus 2 --max-solver-steps 150 --eval-every-steps 10
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import ray

from sgs.common import ray_runtime_env
from sgs.sgs_grpo import GRPORunner, build_configs, parse_args, solver_grpo_update
from sgs.sgs_onpolicy_grpo import verify
from sgs.sgs_simple import phase, response_stats
from sgs.tasks import CONJ_PROMPT, CONJ_PROMPT_V2, TASKS, problem_key, user_msg

# `calib` prompt (analysis/sort_conj_prompt_compare.py) = the v2 Conjecturer prompt with a fixed list length.
_V2_ASK = "a shorter sorting problem whose numbers"
assert CONJ_PROMPT_V2.count(_V2_ASK) == 1
CALIB_CONJ_PROMPT = CONJ_PROMPT_V2.replace(_V2_ASK, "a shorter sorting problem with a list of exactly {n} integers whose numbers")
# v1 calib prompt: the v1 Conjecturer prompt with the same fixed list length (no v2 rules).
_V1_ASK = "a shorter and easier sorting problem. "
assert CONJ_PROMPT.count(_V1_ASK) == 1
CALIB_CONJ_PROMPTS = {"v2": CALIB_CONJ_PROMPT, "v1": CONJ_PROMPT.replace(
    _V1_ASK, "a shorter and easier sorting problem with a list of exactly {n} integers. ")}

# Persists across iterations inside the GRPORunner actor.
CALIB_STATE = {"problems": None, "steps": 0, "seen": None}   # steps = Solver chunks so far; seen: --dedup


def build_solver_guide(args):
    """build_configs without the Conjecturer: the frozen Guide writes the synthetic problems."""
    return {tag: cfg for tag, cfg in build_configs(args).items() if tag != "conj"}


def calibrate(t, args, solver, timing):
    """Current Solver pass@1 per calibration level -> length weights (p (1 - p))^(1/T), appended to calib.jsonl."""
    task, calib, n = TASKS[args.task], CALIB_STATE["problems"], args.calib_k
    with phase(t, "calib", timing, f"{len(calib)} problems x {n} = {len(calib) * n} rollouts"):
        _, texts = solver.generate([task.solver_messages(p) for p in calib], n=n, step=t)
    v = verify(texts, calib, n, task).reshape(len(calib), n).mean(axis=1)
    pass1 = pd.Series(v).groupby([task.level(p) for p in calib]).mean()
    w = (pass1 * (1 - pass1)) ** (1 / args.len_temp)
    w = w / w.sum() if w.sum() > 0 else pd.Series(1 / len(w), index=w.index)
    with open(Path(args.out_dir) / "calib.jsonl", "a") as f:
        f.write(json.dumps({"iter": t, "step": CALIB_STATE["steps"], "pass1": pass1.to_dict(),
                            "weight": w.to_dict()}) + "\n")
    print(f"[iter {t}] calib pass@1: " + " ".join(f"{L}={p:.2f}" for L, p in pass1.items())
          + f"\n[iter {t}] length weights: " + " ".join(f"{L}={x:.3f}" for L, x in w.items() if x > 0), flush=True)
    return pass1, w


def dedup_seen(args, targets):
    """--dedup: the seen set (targets ∪ val ∪ calibration, then every kept synthetic problem), else None."""
    if not args.dedup:
        return None
    if CALIB_STATE["seen"] is None:
        val = TASKS[args.task].load(args.val_dataset)
        CALIB_STATE["seen"] = {problem_key(p) for p in targets + val + CALIB_STATE["problems"]}
    return CALIB_STATE["seen"]


def generate_synth(t, args, targets, guide, rng, w, timing, seen=None):
    """--n-synth problems from the frozen init model, lengths ~ w, example x ~ uniform over targets;
    unparsable ones (and, with `seen`, ones already in seen) re-drawn (up to 3 passes); kept ones are added
    to seen. Returns (conjecture records, problems)."""
    task = TASKS[args.task]
    nrng = np.random.default_rng(args.seed * 1000 + t)
    conjs, synth = [], []
    for _ in range(3):   # re-draw unparsable conjectures so exactly n_synth problems train
        need = args.n_synth - len(synth)
        if need <= 0:
            break
        ns = nrng.choice(w.index, size=need, p=w.values)
        exs = [targets[rng.randrange(len(targets))] for _ in ns]
        with phase(t, "conj_gen", timing, f"{need} prompts (frozen init model)"):
            if hasattr(task, "ssp_messages"):
                msgs = [task.ssp_messages(x, int(n)) for n, x in zip(ns, exs)]
            else:   # sorting
                msgs = [user_msg(CALIB_CONJ_PROMPTS[args.conj_prompt].format(
                    lo=args.lo, hi=args.hi, example_list=str(x), n=int(n))) for n, x in zip(ns, exs)]
            _, texts = guide.generate(msgs, n=1, step=t)
        for n, x, text in zip(ns, exs, texts):
            _, problem = task.conjecture(text)
            dup = seen is not None and problem is not None and problem_key(problem) in seen
            conjs.append({"target": x, "n_req": int(n), "completion": text, "problem": problem, "dup": dup})
            if problem is not None and not dup:
                synth.append(problem)
                if seen is not None:
                    seen.add(problem_key(problem))
    return conjs, synth[:args.n_synth]


def calib_len_iteration(t, args, targets, solved, solver, conj, guide, rng, solver_step=None):
    """One round: calibrate, generate --n-synth problems with the frozen model, on-policy GRPO on them.
    Returns (metrics, samples). solver_step: GRPORunner's per-optimizer-step hook (True = budget spent)."""
    m, timing = {}, {}
    task = TASKS[args.task]
    if CALIB_STATE["problems"] is None:
        CALIB_STATE["problems"] = task.load(args.calib_dataset)
    pass1, w = calibrate(t, args, solver, timing)
    conjs, synth = generate_synth(t, args, targets, guide, rng, w, timing, dedup_seen(args, targets))
    parsed = [c for c in conjs if c["problem"] is not None]

    # --- on-policy Solver GRPO on synth, one optimizer step per chunk --------
    k, M = args.k, args.mini_batch_size
    order = list(range(len(synth)))
    rng.shuffle(order)
    chunks = [order[s:s + M] for s in range(0, len(order) - M + 1, M)]   # drop_last
    if args.reset_optimizer:
        solver.reset_optimizer()
    rates = np.zeros(len(synth))
    trained = np.zeros(len(synth), dtype=bool)
    chunk_metrics, lens, clips, examples = [], [], [], []
    n_correct = 0
    for c_idx, chunk in enumerate(chunks):
        chunk_problems = [synth[p] for p in chunk]
        with phase(t, "solver_gen", timing, f"chunk {c_idx + 1}/{len(chunks)}: "
                   f"{len(chunk)} problems x {k} = {len(chunk) * k} rollouts"):
            rollouts, texts = solver.generate([task.solver_messages(p) for p in chunk_problems], n=k, step=t)
        v = verify(texts, chunk_problems, k, task)
        rates[chunk] = v.reshape(len(chunk), k).mean(axis=1)
        trained[chunk] = True
        n_correct += int(v.sum())
        chunk_metrics.append(solver_grpo_update(t, args, solver, guide, rollouts, v, timing))
        ln, cl = response_stats(rollouts)
        lens.append(ln)
        clips.append(cl)
        examples.append({"problem": chunk_problems[0], "completion": texts[0], "correct": bool(v[0])})
        CALIB_STATE["steps"] += 1
        if solver_step is not None and solver_step(t):
            break

    # --- metrics -------------------------------------------------------------
    keys = {key for cm in chunk_metrics for key in cm}
    m.update({key: float(np.mean([cm[key] for cm in chunk_metrics if key in cm])) for key in keys})
    m["solver/n_opt_steps"] = int(sum(cm["solver/n_opt_steps"] for cm in chunk_metrics))
    m["solver/n_chunks"] = len(chunk_metrics)
    m["solver/n_train_rollouts"] = int(trained.sum()) * k
    m["solver/n_train_correct"] = n_correct
    m["solver/response_len_mean"] = float(np.mean(lens)) if lens else 0.0
    m["solver/response_clip_frac"] = float(np.mean(clips)) if clips else 0.0
    m["synth/n_generated"] = len(conjs)
    m["synth/n_dup"] = sum(c["dup"] for c in conjs)
    m["synth/n_problems"] = len(synth)
    m["synth/parse_rate"] = len(parsed) / max(1, len(conjs))
    m["synth/len_match"] = (float(np.mean([task.level(c["problem"]) == c["n_req"] for c in parsed]))
                            if parsed else 0.0)
    m["synth/mean_len"] = float(np.mean([task.level(p) for p in synth])) if synth else 0.0
    m["synth/mean_n_req"] = float(np.mean([c["n_req"] for c in conjs])) if conjs else 0.0
    m["synth/mean_solve_rate_train"] = float(rates[trained].mean()) if trained.any() else 0.0
    m["calib/steps"] = CALIB_STATE["steps"]
    m.update({f"calib/pass1_L{L}": float(p) for L, p in pass1.items()})
    m.update({f"calib/weight_L{L}": float(x) for L, x in w.items()})
    m.update({f"timing_s/{key}": val for key, val in timing.items()})
    m["cumulative_solve_rate"] = float(np.mean(solved))   # targets get no rollouts: stays 0
    return m, {"conjectures": conjs, "solver_examples": examples[::max(1, len(examples) // 8)]}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--calib-dataset", default="data/sorting/sorting_calib_160_step8_seed2.jsonl",
                    help="labelled calibration set (jsonl in --task's format; level = length / ladder cell)")
    ap.add_argument("--calib-k", type=int, default=8, help="Solver rollouts per calibration problem")
    ap.add_argument("--n-synth", type=int, default=320, help="synthetic problems per round")
    ap.add_argument("--len-temp", type=float, default=1.0,
                    help="temperature T on the length weights (p (1 - p))^(1/T); T > 1 flattens")
    ap.add_argument("--conj-prompt", choices=("v2", "v1"), default="v2", help="calib Conjecturer prompt")
    ap.add_argument("--dedup", action="store_true", help="drop synthetic problems seen before (re-drawn)")
    cal, rest = ap.parse_known_args()
    args = parse_args(rest)
    assert args.task == "sorting" or hasattr(TASKS[args.task], "ssp_messages"), \
        f"sgs_calib_len needs a level-conditioned prompt: sorting or a task with ssp_messages, not {args.task}"
    args.calib_dataset, args.calib_k, args.n_synth, args.len_temp, args.conj_prompt, args.dedup = (
        cal.calib_dataset, cal.calib_k, cal.n_synth, cal.len_temp, cal.conj_prompt, cal.dedup)
    ray.init(runtime_env=ray_runtime_env())
    ray.get(GRPORunner.remote().run.remote(args, calib_len_iteration, build_solver_guide))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference
    # (`sgs.sgs_calib_len.X`) instead of by value from `__main__`.
    from sgs import sgs_calib_len
    sgs_calib_len.main()
