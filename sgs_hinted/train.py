"""Hinted self-play on sorting: a GRPO hint Conjecturer and a GRPO Solver, built on verl.

Three models on the shared GPUs:
    Conjecturer  (trained)  sees a list and its sorted answer, writes a hint
    Solver       (trained)  sorts the list with the hint in its prompt
    ref          (frozen)   base model, KL reference for both (low_var_kl, --kl-coef)

Hints (--hint-type) are numbers the Conjecturer copies from the sorted answer, checked by code:
    prefix   <hint>[a, b, ...]</hint>: m ints, 1 <= m <= L-1, equal to gold[:m]
    masked   <hint>[a, X, c, ...]</hint>: L entries, each an int or X; every int equals gold at
             its position; 1 <= #revealed <= L-1
The Solver sees SOLVER_PROMPT + a canonical rendering of the parsed hint (render_hint).

Loop: the train set is shuffled (--seed) and split into --n-subsets subsets, used one at a time.
For each subset s:
    Conjecturer phase, --conj-steps GRPO steps: --batch-size problems x --group-size hints;
        each valid hint gets --k Solver rollouts -> pass rate p; reward p(1-p) (invalid -> 0);
        GRPO advantages over each problem's hints; one optimizer step.
    Solver phase, --solver-steps GRPO steps: --batch-size problems x 1 hint, --k Solver rollouts
        each; problems with an invalid hint, 0/k or k/k correct are dropped; one GRPO step on the
        rest (padded with mask_pad; skipped if none left).
    Eval the Solver without hints on --val-dataset (pass@--eval-n); save Solver and Conjecturer
        to ckpt/iter_{s:04d}/ and delete the previous subset's checkpoint.
--reset-optimizer: fresh Adam state for each model at the start of each of its phases.

Outputs in --out-dir:
    args.json, splits.json (train-row indices per subset)
    metrics.jsonl        one row per step: phase, iter (= subset), conj/total_steps, solver/total_steps
    samples/step_XXXX.json            example hints / Solver attempts of that step
    eval_samples/step_XXXX.jsonl      val rows (split, list, completion, correct) at Solver step XXXX
    eval_samples/metrics.jsonl        val/pass@n/len_L per eval
    ckpt/iter_XXXX/{solver,conj}      latest subset only (verl FSDP + hf_model)

Usage (2 GPUs; see files/scripts/sgs_hinted/train_sorting_qwen3_4b.sbatch):
    python -m sgs_hinted.train --dataset data/sorting/sorting_1000_L128.jsonl \
        --val-dataset data/sorting/sorting_val_1600_step8.jsonl --hint-type prefix --out-dir runs/x
"""

import argparse
import json
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import ray

from sgs.common import SOLVER_PROMPT, load_targets, parse_sorted, ray_runtime_env, user_msg
from sgs.sgs_grpo import grpo_advantages
from sgs.sgs_simple import Policy, build_verl_config, evaluate, phase, response_stats


# =============================================================================
# §1 Args + configs
# =============================================================================

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Hinted self-play: GRPO hint Conjecturer + GRPO Solver")
    ap.add_argument("--dataset", required=True, help="sorting jsonl (`list` per row)")
    ap.add_argument("--val-dataset", required=True, help="scored without hints after each subset")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hint-type", choices=["prefix", "masked"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="init for all three models")
    ap.add_argument("--n-gpus", type=int, default=2)
    ap.add_argument("--n-subsets", type=int, default=5)
    ap.add_argument("--conj-steps", type=int, default=10, help="Conjecturer GRPO steps per subset")
    ap.add_argument("--solver-steps", type=int, default=10, help="Solver GRPO steps per subset")
    ap.add_argument("--batch-size", type=int, default=32, help="problems per step")
    ap.add_argument("--group-size", type=int, default=8, help="hints per problem (Conjecturer GRPO group)")
    ap.add_argument("--k", type=int, default=8, help="Solver rollouts per hinted problem")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--micro-batch-size-per-gpu", type=int, default=4)
    ap.add_argument("--kl-coef", type=float, default=0.001, help="low_var_kl vs the frozen base; 0 = off")
    ap.add_argument("--clip-ratio", type=float, default=0.2)
    ap.add_argument("--reset-optimizer", action="store_true",
                    help="fresh Adam state for each model at the start of each of its phases")
    ap.add_argument("--thinking", action="store_true", help="enable_thinking=True (all models)")
    ap.add_argument("--prompt-length", type=int, default=4096)
    ap.add_argument("--response-length", type=int, default=4096, help="all three models")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--no-offload", action="store_true")
    ap.add_argument("--model-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--eval-n", type=int, default=1, help="val samples per list")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default="sgs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-wandb", action="store_true")
    return ap.parse_args(argv)


def build_configs(args):
    """{tag: verl config}; Solver and Conjecturer get verl's GRPO loss (PPO clip, token-mean,
    low_var_kl). Mini-batch = batch_size x k = batch_size x group_size sequences: one
    optimizer step per training step."""
    from omegaconf import OmegaConf

    assert args.k == args.group_size, "one mini-batch size for both models"
    seq_args = argparse.Namespace(**{**vars(args), "mini_batch_size": args.batch_size * args.k})
    cfgs = {tag: build_verl_config(seq_args, tag, args.response_length)
            for tag in ("solver", "conj", "ref")}
    a = "actor_rollout_ref.actor"
    for tag in ("solver", "conj"):
        for key, val in {"policy_loss.loss_mode": "vanilla",
                         "loss_agg_mode": "token-mean",
                         "clip_ratio": args.clip_ratio,
                         "clip_ratio_low": args.clip_ratio,
                         "clip_ratio_high": args.clip_ratio,
                         "use_kl_loss": args.kl_coef > 0,
                         "kl_loss_coef": args.kl_coef,
                         "kl_loss_type": "low_var_kl"}.items():
            OmegaConf.update(cfgs[tag], f"{a}.{key}", val)
    return cfgs


# =============================================================================
# §2 Prompts + hints
# =============================================================================

CONJ_PROMPT = (
    "A language model is asked to sort this list of {L} integers in ascending order:\n\n"
    "List: {xs}\n\n"
    "The correct sorted answer is:\n\n"
    "Sorted: {gold}\n\n"
    "The model sees the list plus a hint. We sample it {n} times. We want a hint that makes the "
    "problem neither trivial nor impossible: the model should get the exact sorted list right in "
    "about half of the {n} attempts.\n\n"
    "{rule}\n\n"
    "Return only the hint inside <hint>...</hint>, e.g. {example}"
)
RULES = {
    "prefix": ("The hint reveals the first m numbers of the sorted answer, for any m from 1 to {M}. "
               "Revealing more numbers makes the task easier. Choose m and copy those m numbers "
               "exactly as they appear at the start of the sorted answer.",
               "<hint>[3, 8, 15]</hint>"),
    "masked": ("The hint is the sorted answer with some numbers hidden: write all {L} numbers in "
               "order, replacing each hidden number with X. Reveal at least 1 and hide at least 1. "
               "Hiding more numbers makes the task harder. Copy every revealed number exactly.",
               "<hint>[3, X, 15, X, 42]</hint>"),
}
SOLVER_HINT = {
    "prefix": "\n\nHint: The first {m} numbers of the sorted list are: {hint}.",
    "masked": "\n\nHint: The sorted list, with some numbers hidden as X: {hint}.",
}

_HINT_RE = re.compile(r"<hint>(.*?)</hint>", re.DOTALL)
_INT_RE = re.compile(r"-?\d+")


def conj_messages(xs, hint_type, n):
    rule, example = RULES[hint_type]
    L = len(xs)
    return user_msg(CONJ_PROMPT.format(L=L, xs=xs, gold=sorted(xs), n=n, example=example,
                                       rule=rule.format(L=L, M=L - 1)))


def parse_hint(text, hint_type):
    """Last <hint>[...]</hint> after any </think> -> list of int (masked: int or None for X),
    or None if missing / not a bracketed list of those entries."""
    found = _HINT_RE.findall(text.split("</think>")[-1])
    if not found:
        return None
    body = found[-1].strip()
    if not (body.startswith("[") and body.endswith("]")) or not body[1:-1].strip():
        return None
    out = []
    for tok in body[1:-1].split(","):
        tok = tok.strip()
        if _INT_RE.fullmatch(tok):
            out.append(int(tok))
        elif hint_type == "masked" and tok == "X":
            out.append(None)
        else:
            return None
    return out


def valid_hint(hint, gold, hint_type):
    """Does the parsed hint follow the rules (copied numbers, 1..L-1 revealed)?"""
    L = len(gold)
    if hint is None:
        return False
    if hint_type == "prefix":
        return 1 <= len(hint) <= L - 1 and hint == gold[:len(hint)]
    revealed = [i for i, h in enumerate(hint) if h is not None]
    return (len(hint) == L and 1 <= len(revealed) <= L - 1
            and all(hint[i] == gold[i] for i in revealed))


def revealed_frac(hint, L):
    return sum(h is not None for h in hint) / L


def render_hint(hint, hint_type):
    body = "[" + ", ".join("X" if h is None else str(h) for h in hint) + "]"
    return SOLVER_HINT[hint_type].format(m=len(hint), hint=body)


def solver_hint_messages(xs, hint, hint_type):
    return user_msg(SOLVER_PROMPT.format(list_str=str(xs)) + render_hint(hint, hint_type))


def learnability(p):
    return p * (1.0 - p)


# =============================================================================
# §3 Data
# =============================================================================

def split_subsets(n, n_subsets, rng):
    """Seeded shuffle of range(n), cut into n_subsets equal parts (remainder dropped)."""
    idx = list(range(n))
    rng.shuffle(idx)
    size = n // n_subsets
    return [idx[s * size:(s + 1) * size] for s in range(n_subsets)]


def draws(subset, B, rng):
    """Endless stream of B-sized batches from `subset`, without replacement within a pass;
    each pass is a fresh shuffle (a batch may straddle two passes)."""
    queue = []
    while True:
        while len(queue) < B:
            perm = list(subset)
            rng.shuffle(perm)
            queue += perm
        yield queue[:B]
        queue = queue[B:]


def keep_groups(correct, k):
    """Indices of groups (k consecutive flags) with 0 < #correct < k."""
    c = np.asarray(correct, dtype=bool).reshape(-1, k).sum(1)
    return np.flatnonzero((c > 0) & (c < k))


# =============================================================================
# §4 Steps
# =============================================================================

def hinted_solve(step, args, solver, tasks, hints, timing, name):
    """k Solver rollouts per (task, hint). Returns (rollouts, texts, correct flags)."""
    k = args.k
    with phase(step, name, timing, f"{len(tasks)} hinted problems x {k} attempts"):
        rollouts, texts = solver.generate(
            [solver_hint_messages(xs, h, args.hint_type) for xs, h in zip(tasks, hints)], n=k, step=step)
    correct = [parse_sorted(texts[j]) == sorted(tasks[j // k]) for j in range(len(texts))]
    return rollouts, texts, np.array(correct, dtype=bool)


def write_hints(step, args, conj, tasks, g, timing, name="conj_gen"):
    with phase(step, name, timing, f"{len(tasks)} problems x {g} hints"):
        rollouts, texts = conj.generate([conj_messages(xs, args.hint_type, args.k) for xs in tasks],
                                        n=g, step=step)
    hints = [parse_hint(x, args.hint_type) for x in texts]
    valid = [valid_hint(h, sorted(tasks[j // g]), args.hint_type) for j, h in enumerate(hints)]
    return rollouts, texts, hints, np.array(valid, dtype=bool)


def kl_ref(step, args, ref, rollouts, timing, name):
    if args.kl_coef <= 0:
        return None
    with phase(step, name, timing, f"{len(rollouts)} rollouts (frozen base = KL ref)"):
        return ref.log_probs(rollouts)


def conj_step(step, args, tasks, conj, solver, ref):
    """One GRPO step of the Conjecturer on `tasks`. Returns (metrics, samples)."""
    m, timing = {}, {}
    g, k = args.group_size, args.k
    rollouts, texts, hints, valid = write_hints(step, args, conj, tasks, g, timing)
    rates = np.full(len(hints), np.nan)
    idx = np.flatnonzero(valid)
    if len(idx):
        _, _, correct = hinted_solve(step, args, solver, [tasks[j // g] for j in idx],
                                     [hints[j] for j in idx], timing, "conj_solver_gen")
        rates[idx] = correct.reshape(len(idx), k).mean(1)
    rewards = np.where(valid, learnability(np.nan_to_num(rates)), 0.0)
    adv = grpo_advantages(rewards, g)
    m.update({"conj/parse_rate": float(np.mean([h is not None for h in hints])),
              "conj/valid_rate": float(valid.mean()),
              "conj/reward": float(rewards.mean()),
              "conj/frac_zero_adv_groups": float((np.abs(adv.reshape(-1, g)).sum(1) == 0).mean())})
    if len(idx):
        r = rates[idx]
        m.update({"conj/mean_p": float(r.mean()),
                  "conj/frac_p0": float((r == 0).mean()), "conj/frac_p1": float((r == 1).mean()),
                  "conj/revealed_frac": float(np.mean([revealed_frac(hints[j], len(tasks[j // g]))
                                                       for j in idx]))})
    m["conj/updated"] = int(np.any(adv))
    if np.any(adv):
        ref_lp = kl_ref(step, args, ref, rollouts, timing, "conj_ref")
        with phase(step, "conj_update", timing, f"{len(adv)} rows -> 1 optimizer step"):
            m.update({f"conj/{key}": v for key, v in
                      conj.update(rollouts, np.arange(len(adv)), adv, ref_log_probs=ref_lp).items()})
    m["conj/response_len_mean"], m["conj/response_clip_frac"] = response_stats(rollouts)
    m.update({f"timing_s/{key}": v for key, v in timing.items()})
    samples = [{"list": tasks[j // g], "completion": texts[j], "valid": bool(valid[j]),
                "revealed_frac": revealed_frac(hints[j], len(tasks[j // g])) if valid[j] else None,
                "p": None if np.isnan(rates[j]) else float(rates[j]), "reward": float(rewards[j])}
               for j in range(0, len(texts), max(1, len(texts) // 16))]
    return m, samples


def solver_step(step, args, tasks, conj, solver, ref):
    """One GRPO step of the Solver on `tasks`, each with 1 Conjecturer hint. Returns (metrics, samples)."""
    m, timing = {}, {}
    k = args.k
    _, _, hints, valid = write_hints(step, args, conj, tasks, 1, timing, "solver_conj_gen")
    idx = np.flatnonzero(valid)
    m.update({"solver/n_problems": len(tasks), "solver/n_valid_hints": len(idx),
              "solver/n_kept": 0, "solver/updated": 0})
    if not len(idx):
        print(f"[step {step}] solver: no valid hints, step skipped", flush=True)
        return m, []
    probs, hs = [tasks[j] for j in idx], [hints[j] for j in idx]
    rollouts, texts, correct = hinted_solve(step, args, solver, probs, hs, timing, "solver_gen")
    c = correct.reshape(-1, k).sum(1)
    keep = keep_groups(correct, k)
    m.update({"solver/frac_correct": float(correct.mean()), "solver/n_kept": len(keep),
              "solver/n_drop_0": int((c == 0).sum()), "solver/n_drop_k": int((c == k).sum()),
              "solver/revealed_frac": float(np.mean([revealed_frac(h, len(xs)) for xs, h in zip(probs, hs)]))})
    m["solver/response_len_mean"], m["solver/response_clip_frac"] = response_stats(rollouts)
    if len(keep):
        rows = (keep[:, None] * k + np.arange(k)).reshape(-1)
        sub = rollouts.select_idxs(rows)
        adv = grpo_advantages(correct[rows].astype(float), k)
        ref_lp = kl_ref(step, args, ref, sub, timing, "solver_ref")
        with phase(step, "solver_update", timing, f"{len(rows)} rows ({len(keep)} problems) -> 1 optimizer step"):
            m.update({f"solver/{key}": v for key, v in
                      solver.update(sub, np.arange(len(rows)), adv, ref_log_probs=ref_lp,
                                    mask_pad=True).items()})
        m["solver/updated"] = 1
    else:
        print(f"[step {step}] solver: every problem 0/{k} or {k}/{k}, step skipped", flush=True)
    m.update({f"timing_s/{key}": v for key, v in timing.items()})
    samples = [{"list": probs[j // k], "hint": render_hint(hs[j // k], args.hint_type),
                "completion": texts[j], "correct": bool(correct[j])}
               for j in range(0, len(texts), max(1, len(texts) // 16))]
    return m, samples


# =============================================================================
# §5 Runner + main
# =============================================================================

@ray.remote(num_cpus=1)
class HintedRunner:
    """Owns the three Policies and the loop (verl's managers expect to be driven from a Ray actor)."""

    def run(self, args):
        from transformers import AutoTokenizer
        from verl.single_controller.ray import RayResourcePool

        rng = random.Random(args.seed)
        out_dir = Path(args.out_dir)
        for sub in ("samples", "eval_samples"):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
        (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

        train = load_targets(args.dataset)
        val = load_targets(args.val_dataset)
        subsets = split_subsets(len(train), args.n_subsets, rng)
        (out_dir / "splits.json").write_text(json.dumps(subsets))
        print(f"[data] {len(train)} train lists -> {args.n_subsets} subsets of {len(subsets[0])}; "
              f"{len(val)} val lists", flush=True)

        tok = AutoTokenizer.from_pretrained(args.model)
        pool = RayResourcePool(process_on_nodes=[args.n_gpus], use_gpu=True,
                               max_colocate_count=3, name_prefix="hsgs")
        policies = {}
        for tag, cfg in build_configs(args).items():
            print(f"[init] {tag}", flush=True)
            policies[tag] = Policy(tag, cfg, pool, tok)
        solver, conj, ref = policies["solver"], policies["conj"], policies["ref"]

        wandb = None
        if not args.no_wandb:
            import wandb
            wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args), dir=str(out_dir))
            print(f"[wandb] {wandb.run.url}", flush=True)

        totals = {"conj": 0, "solver": 0}

        def run_eval(step):
            ev, rows = evaluate(step, val, solver, n=args.eval_n, prefix="val")
            name = f"step_{totals['solver']:04d}"
            with open(out_dir / "eval_samples" / f"{name}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            with open(out_dir / "eval_samples" / "metrics.jsonl", "a") as f:
                f.write(json.dumps({"solver/total_steps": totals["solver"], **ev}) + "\n")
            print(f"[eval {name}] " + " ".join(f"{k}={v:.4g}" for k, v in ev.items()), flush=True)
            if wandb is not None:
                wandb.log(ev, step=step)

        def log(step, s, name, metrics, samples, t0):
            metrics.update({"phase": name, "iter": s, "step": step, "time/step_sec": time.time() - t0,
                            "conj/total_steps": totals["conj"], "solver/total_steps": totals["solver"]})
            print(f"[step {step}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                               for k, v in sorted(metrics.items())), flush=True)
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(metrics) + "\n")
            with open(out_dir / "samples" / f"step_{step:04d}.json", "w") as f:
                json.dump({"phase": name, "samples": samples}, f, indent=1)
            if wandb is not None:
                wandb.log(metrics, step=step)

        run_eval(0)
        step = 0
        for s, subset in enumerate(subsets, start=1):
            tasks_of = lambda ids: [train[i] for i in ids]   # noqa: E731
            for name, policy, n_steps, fn in (("conj", conj, args.conj_steps, conj_step),
                                              ("solver", solver, args.solver_steps, solver_step)):
                if args.reset_optimizer:
                    policy.reset_optimizer()
                    print(f"[subset {s}] reset_optimizer {name}", flush=True)
                batches = draws(subset, args.batch_size, rng)
                for _ in range(n_steps):
                    step += 1
                    t0 = time.time()
                    metrics, samples = fn(step, args, tasks_of(next(batches)), conj, solver, ref)
                    totals[name] += 1
                    log(step, s, name, metrics, samples, t0)
            run_eval(step)
            ckpt = out_dir / "ckpt" / f"iter_{s:04d}"
            for tag, policy in (("solver", solver), ("conj", conj)):
                policy.save(ckpt / tag, step)
            prev = out_dir / "ckpt" / f"iter_{s - 1:04d}"
            if prev.exists():
                shutil.rmtree(prev)
                print(f"[subset {s}] deleted {prev}", flush=True)

        if wandb is not None:
            wandb.finish()


def main():
    args = parse_args()
    ray.init(runtime_env=ray_runtime_env())
    ray.get(HintedRunner.remote().run.remote(args))


if __name__ == "__main__":
    # Re-import under the package name so Ray pickles our classes by reference.
    from sgs_hinted import train
    train.main()
