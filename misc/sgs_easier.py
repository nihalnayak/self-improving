"""Easier dice / Sokoban / Countdown tasks from the SGS Conjecturer prompt, and Qwen3-4B pass@k on them.

Seeds are the hardest anchor level only: dice L16 (5 dice, up to d20) from the rg_levels benchmark
items, Sokoban L7 (10x10, 6 boxes) from data/sokoban/sokoban_val_700.jsonl, Countdown L16 (12 numbers
<= 300, target <= 8000; RG's table stops at L10, so L11-L16 extend it along the RG generator's
limits and seeds come from that generator). Sokoban uses sgs.tasks unchanged, Countdown its Solver,
verifier and Conjecturer prompt with the size limits lifted to L16; dice gets the same Conjecturer template with the domain mapped onto
dice. The Conjecturer's own solution is ignored for labels (as in SGS) and only reported.

Qwen3-4B, thinking off, writes --n-conj problems per seed; it then solves every parsed problem and
every seed --n-solve times with the task's Solver prompt (thinking off).

Usage:
    python -m misc.sgs_easier --print-prompts
    python -m misc.sgs_easier
"""

import argparse
import json
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from misc.rg_levels import LEVELS
from sgs.tasks import (_COUNTDOWN_BOUNDS, _PROBLEM_RE, _SOKOBAN_BOUNDS, Countdown, Sokoban, _countdown_correct,
                       _countdown_inputs, _sokoban_correct, user_msg)

DICE_SOLVER_PROMPT = (
    "Solve the following dice probability problem.\n\n"
    "Dice: {dice}\nThreshold: {threshold}\n\n"
    "Each entry in Dice is the number of sides of one fair die whose faces are numbered "
    "from 1 to that number. All dice are rolled at once. Find the probability that the sum "
    "of all dice is at least the threshold.\n\n"
    "Return only the probability as a reduced fraction on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{3/8}}."
)

# Countdown/Sokoban CONJ_PROMPT with the domain mapped onto dice.
DICE_CONJ_PROMPT = (
    "I am learning to solve dice probability problems: given dice rolled together, find the "
    "probability that their sum is at least a threshold. This is the task I ultimately want "
    "to solve. Here is one example dice problem for reference:\n\n"
    "Dice: {dice}\nThreshold: {threshold}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller or easier dice problem. Learning to solve this simpler "
    "task will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler dice problem and its solution. "
    "Create a new problem rather than copying the reference or using an "
    "obvious canonical example. Explore varied numbers of dice, die sizes "
    "and thresholds while practicing skills useful for the reference problem.\n\n"
    "Use 1-5 dice, each with 2-20 sides, and a positive integer threshold that "
    "some roll can reach. The solution is the probability that the sum of all "
    "dice is at least the threshold, as a reduced fraction.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with your actual dice, threshold and fraction. The placeholders "
    "do not prescribe particular values or a fixed number of dice:\n\n"
    '<problem>\n{{"dice": [s1, s2, ...], "threshold": t}}\n</problem>\n'
    "<solution>\np/q\n</solution>\n\n"
    "Write the problem as valid JSON with integer values and the fraction "
    "on a single line. Do not include reasoning, explanations, Markdown "
    "fences, LaTeX or text outside these two blocks."
)

_RETURN = "Return exactly the following two blocks"
DICE_TARGET = ("Target difficulty: level {t} of 16. Use exactly {n} dice, and make the largest die have "
               "exactly {s} sides.\n\n")
SOKOBAN_TARGET = ("Target difficulty: level {t} of 7. Make the longer side of the board exactly {size} cells "
                  "and use exactly {boxes} box(es).\n\n")
# RG Table 4 levels L1-L10, then L11-L16: one more number per level, values <= 300 (RG generator cap).
COUNTDOWN_LADDER = _COUNTDOWN_BOUNDS + tuple((n, 300, 5000 + 500 * (n - 6)) for n in range(7, 13))
_COUNTDOWN_LIMITS = ("Use 2-6 positive integer numbers, each at most 300, and a positive integer target at most 5000.",
                     "Use 2-12 positive integer numbers, each at most 300, and a positive integer target at most 8000.")
COUNTDOWN_TARGET = ("Target difficulty: level {t} of 16. Use exactly {n} numbers, make the largest number "
                    "exactly {v}, and keep the target at most {m}.\n\n")
# Explicit-difficulty grid: every level-table cell, (t, params) per task.
TARGETS = {
    "dice": [(t, {"n": a["num_dice"], "s": a["max_dice_size"]}) for t, a in enumerate(LEVELS["dice"], 1)],
    "sokoban": [(t, {"size": size, "boxes": boxes}) for t, (size, boxes, _) in enumerate(_SOKOBAN_BOUNDS, 1)],
    "countdown": [(t, {"n": n, "v": v, "m": m}) for t, (n, v, m) in enumerate(COUNTDOWN_LADDER, 1)],
}


def with_target(prompt, sentence):
    assert prompt.count(_RETURN) == 1
    return prompt.replace(_RETURN, sentence + _RETURN)


RG_LEVELS_ITEMS = "/n/netscratch/dam_lab/Lab/nnayak1/rg_levels/Qwen_Qwen3-4B/items.jsonl"
_SOLUTION_RE = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)


def dice_prob(dice, threshold):
    dist = Counter({0: 1})
    total = 1
    for s in dice:
        new = Counter()
        for k, v in dist.items():
            for face in range(1, s + 1):
                new[k + face] += v
        dist, total = new, total * s
    return Fraction(sum(v for k, v in dist.items() if k >= threshold), total)


def parse_fraction(s):
    m = re.fullmatch(r"\s*(\d+)\s*(?:/\s*(\d+)\s*)?", s or "")
    if not m or m.group(2) == "0":
        return None
    return Fraction(int(m.group(1)), int(m.group(2) or 1))


def last_boxed(text):
    """Content of the last \\boxed{...} after the thinking trace, with nested braces intact."""
    text = text.rsplit("</think>", 1)[-1]
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def to_fraction(s):
    """parse_fraction after rewriting \\frac / \\dfrac / \\tfrac{a}{b} as a/b."""
    if s is None:
        return None
    s = re.sub(r"\\[dt]?frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}", r"\1/\2", s)
    return parse_fraction(s.replace("$", ""))


class Dice:
    @staticmethod
    def solver_messages(p):
        return user_msg(DICE_SOLVER_PROMPT.format(dice=p["dice"], threshold=p["threshold"]))

    @staticmethod
    def verify(text, p):
        return to_fraction(last_boxed(text)) == dice_prob(p["dice"], p["threshold"])

    @staticmethod
    def conj_messages(p, target=None):
        text = DICE_CONJ_PROMPT.format(dice=p["dice"], threshold=p["threshold"])
        if target:
            text = with_target(text, DICE_TARGET.format(t=target[0], **target[1]))
        return user_msg(text)

    @staticmethod
    def exact_params(p, params):
        return len(p["dice"]) == params["n"] and max(p["dice"]) == params["s"]

    @staticmethod
    def conjecture(text):
        problems = [p.strip() for p in _PROBLEM_RE.findall(text) if p.strip()]
        if not problems:
            return None
        try:
            row = json.loads(problems[-1])
            dice, t = row["dice"], row["threshold"]
        except (ValueError, TypeError, KeyError):
            return None
        if not (isinstance(dice, list) and 1 <= len(dice) <= 5 and all(type(s) is int and 2 <= s <= 20 for s in dice)
                and type(t) is int and 1 <= t <= sum(dice)):
            return None
        level = next(i for i, a in enumerate(LEVELS["dice"], 1)
                     if len(dice) <= a["num_dice"] and max(dice) <= a["max_dice_size"])
        return {"dice": dice, "threshold": t, "level": level}

    @staticmethod
    def own_solution_ok(text, p):
        sols = _SOLUTION_RE.findall(text)
        return bool(sols) and parse_fraction(sols[-1].strip()) == dice_prob(p["dice"], p["threshold"])


class SokobanEasier:
    """sgs.tasks.Sokoban with the seed-only conj_messages signature."""
    solver_messages = staticmethod(Sokoban.solver_messages)
    verify = staticmethod(Sokoban.verify)

    @staticmethod
    def conj_messages(p, target=None):
        msgs = Sokoban.conj_messages(p, None, None)
        if target:
            msgs[-1]["content"] = with_target(msgs[-1]["content"], SOKOBAN_TARGET.format(t=target[0], **target[1]))
        return msgs

    @staticmethod
    def exact_params(p, params):
        b = p["board"]
        return (max(len(b), len(b[0])) == params["size"]
                and sum(r.count("@") + r.count("$") for r in b) == params["boxes"])

    @staticmethod
    def conjecture(text):
        return Sokoban.conjecture(text)[1]

    @staticmethod
    def own_solution_ok(text, p):
        sols = _SOLUTION_RE.findall(text)
        return bool(sols) and _sokoban_correct("".join(sols[-1].split()), p["board"])


class CountdownEasier:
    """sgs.tasks.Countdown with the seed-only conj_messages signature."""
    solver_messages = staticmethod(Countdown.solver_messages)
    verify = staticmethod(Countdown.verify)

    @staticmethod
    def conj_messages(p, target=None):
        msgs = Countdown.conj_messages(p, None, None)
        assert msgs[-1]["content"].count(_COUNTDOWN_LIMITS[0]) == 1
        msgs[-1]["content"] = msgs[-1]["content"].replace(*_COUNTDOWN_LIMITS)
        if target:
            msgs[-1]["content"] = with_target(msgs[-1]["content"], COUNTDOWN_TARGET.format(t=target[0], **target[1]))
        return msgs

    @staticmethod
    def exact_params(p, params):
        return len(p["numbers"]) == params["n"] and max(p["numbers"]) == params["v"] and p["target"] <= params["m"]

    @staticmethod
    def conjecture(text):
        """Countdown.conjecture's parse, labelled with COUNTDOWN_LADDER (it rejects anything above L10)."""
        problems = [p.strip() for p in _PROBLEM_RE.findall(text) if p.strip()]
        try:
            numbers, t = _countdown_inputs(json.loads(problems[-1]))
        except (IndexError, ValueError, TypeError, KeyError):
            return None
        level = next((i for i, (n, v, m) in enumerate(COUNTDOWN_LADDER, 1)
                      if len(numbers) <= n and max(numbers) <= v and t <= m), None)
        return level and {"numbers": numbers, "target": t, "level": level}

    @staticmethod
    def own_solution_ok(text, p):
        sols = _SOLUTION_RE.findall(text)
        return bool(sols) and _countdown_correct(sols[-1].strip(), p)


TASKS = {"dice": Dice, "sokoban": SokobanEasier, "countdown": CountdownEasier}


def load_seeds(task, n, seed):
    if task == "dice":
        rows = []
        for line in open(RG_LEVELS_ITEMS):
            r = json.loads(line)
            if r["task"] == "dice" and r["level"] == 16:
                m = re.search(r"dice: (.*?)\. What are the odds of rolling (\d+) or higher", r["question"])
                rows.append({"dice": [int(d.split("d")[1]) for d in m.group(1).split(", ")],
                             "threshold": int(m.group(2)), "level": 16})
    elif task == "countdown":
        from reasoning_gym.factory import create_dataset
        n_max, v_max, m_max = COUNTDOWN_LADDER[-1]
        ds = create_dataset("countdown", min_numbers=n_max, max_numbers=n_max, min_value=1, max_value=v_max,
                            min_target=1, max_target=m_max, seed=seed, size=4 * n)
        rows = []
        for i in range(len(ds)):
            try:
                e = ds[i]
            except ValueError:  # RG can exhaust its candidate attempts
                continue
            p = {"numbers": sorted(e["metadata"]["numbers"]), "target": e["metadata"]["target"],
                 "level": len(COUNTDOWN_LADDER)}
            if Countdown.verify("\\boxed{" + e["answer"] + "}", p):
                rows.append(p)
    else:
        rows = [json.loads(l) for l in open("data/sokoban/sokoban_val_700.jsonl")]
        rows = [{"board": r["board"], "level": r["level"]} for r in rows if r["level"] == 7]
    return random.Random(seed).sample(rows, n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--tasks", default="dice,sokoban")
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--n-conj", type=int, default=8, help="Conjecturer samples per seed")
    ap.add_argument("--n-solve", type=int, default=8, help="Solver samples per problem")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/sgs_easier/qwen3-4b"))
    ap.add_argument("--print-prompts", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    seeds = {t: load_seeds(t, args.n_seeds, args.seed) for t in args.tasks.split(",")}
    if args.print_prompts:
        for t, ss in seeds.items():
            print(f"===== {t} Conjecturer (open) =====\n{render(TASKS[t].conj_messages(ss[0]))}")
            print(f"===== {t} Conjecturer (explicit, target {TARGETS[t][0]}) =====\n"
                  f"{render(TASKS[t].conj_messages(ss[0], TARGETS[t][0]))}")
            print(f"===== {t} Solver =====\n{render(TASKS[t].solver_messages(ss[0]))}")
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192, seed=args.seed,
              gpu_memory_utilization=0.85, enable_prefix_caching=True)
    sp = lambda n: SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Conjecture.
    conj, items = [], []  # items: (task, kind, seed_idx, problem, variant, target)
    for t, ss in seeds.items():
        reqs = [(i, None) for i in range(len(ss))] + [(i, tg) for i in range(len(ss)) for tg in TARGETS[t]]
        outs = llm.generate([render(TASKS[t].conj_messages(ss[i], tg)) for i, tg in reqs], sp(args.n_conj))
        items += [(t, "seed", i, s, None, None) for i, s in enumerate(ss)]
        for (i, tg), req in zip(reqs, outs):
            variant, target = ("explicit", tg[0]) if tg else ("open", None)
            for o in req.outputs:
                p = TASKS[t].conjecture(o.text)
                conj.append({"task": t, "seed_idx": i, "variant": variant, "target": target, "text": o.text,
                             "finish": o.finish_reason, "problem": p,
                             "own_solution_ok": p is not None and TASKS[t].own_solution_ok(o.text, p),
                             "on_target": bool(p and tg and p["level"] == tg[0]),
                             "exact_params": bool(p and tg and TASKS[t].exact_params(p, tg[1]))})
                if p is not None:
                    items.append((t, "conj", i, p, variant, target))
    with open(args.out_dir / "conjectures.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in conj)

    # 2) Solve seeds and parsed conjectures.
    outs = llm.generate([render(TASKS[t].solver_messages(p)) for t, _, _, p, _, _ in items], sp(args.n_solve))
    rows = []
    for (t, kind, i, p, variant, target), req in zip(items, outs):
        oks = [TASKS[t].verify(o.text, p) for o in req.outputs]
        rows.append({"task": t, "kind": kind, "seed_idx": i, "variant": variant, "target": target,
                     "problem": p, "oks": oks,
                     "truncated": sum(o.finish_reason == "length" for o in req.outputs),
                     "completions": [o.text for o in req.outputs]})
    with open(args.out_dir / "eval.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    # 3) Summary: one row per task x variant x target (seeds first); empty groups print n=0 only.
    pct = lambda a, b: f"{100 * a / b:5.1f}" if b else "    -"
    print(f"\n{'task':<8}{'group':<14}{'n_out':>6}{'valid%':>8}{'on_tgt%':>8}{'exact%':>8}"
          f"{'n_prob':>7}{'pass@1':>8}{'pass@' + str(args.n_solve):>8}{'trunc%':>8}")
    for t in seeds:
        groups = [("seed", None, None)] + [("conj", "open", None)] + [("conj", "explicit", tg) for tg, _ in TARGETS[t]]
        for kind, variant, target in groups:
            cs = [c for c in conj if c["task"] == t and c["variant"] == variant and c["target"] == target]
            rs = [r for r in rows if r["task"] == t and r["kind"] == kind and r["variant"] == variant
                  and r["target"] == target]
            valid = [c for c in cs if c["problem"]]
            n = sum(len(r["oks"]) for r in rs)
            label = "seed" if kind == "seed" else (variant if target is None else f"explicit L{target}")
            print(f"{t:<8}{label:<14}{len(cs) if kind == 'conj' else '-':>6}{pct(len(valid), len(cs)):>8}"
                  f"{pct(sum(c['on_target'] for c in cs), len(cs)) if target else '    -':>8}"
                  f"{pct(sum(c['exact_params'] for c in cs), len(cs)) if target else '    -':>8}"
                  f"{len(rs):>7}{pct(sum(map(sum, (r['oks'] for r in rs))), n):>8}"
                  f"{pct(sum(any(r['oks']) for r in rs), len(rs)):>8}{pct(sum(r['truncated'] for r in rs), n):>8}")
    print(f"[saved] {args.out_dir}/conjectures.jsonl, eval.jsonl")


if __name__ == "__main__":
    main()
