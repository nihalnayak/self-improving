"""Can Qwen3-4B write easier RG string_manipulation / lcm tasks, and can RG verify them?

Seeds are RG problems at the hardest curriculum level (global level 3). Qwen3-4B, thinking off, writes
--n-conj problems per (seed, variant, target) with the SGS Conjecturer prompt mapped onto each domain:
open (no target) and explicit targets on 20-level ladders (SM_LEVELS, LCM_LEVELS), stated as exact constraints.
string_manipulation has two variants: `free` (only the reference rules) and `bank` (all 20 RG rule
sentences listed, to be copied word for word). A string_manipulation task is RG-verifiable when every
rule matches an RG rule sentence (exact, else after normalising case/space/quotes/period), so RG's own
simulator (_get_all_transforms) gives the gold answer; an lcm task is verifiable when it parses.

Usage:
    python -m misc.rg_easier --print-prompts
    python -m misc.rg_easier
"""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

from reasoning_gym.factory import create_curriculum, create_dataset

from sgs.tasks import _PROBLEM_RE, user_msg

_SOLUTION_RE = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)
_RETURN = "Return exactly the following two blocks"

SM_CONJ_PROMPT = (
    "I am learning to solve string transformation problems: apply an ordered list of rewrite rules "
    "to a string and report the final string. This is the task I ultimately want to solve. Here is "
    "one example problem for reference:\n\n"
    "Rules:\n{rules}\nString: {string}\n\n"
    "{bank}"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller or easier string transformation problem. Learning to solve this simpler "
    "task will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler problem and its solution. "
    "Create a new problem rather than copying the reference or using an "
    "obvious canonical example. Explore varied rules and strings while practicing "
    "skills useful for the reference problem.\n\n"
    "The rules are evaluated in order: at each step the first applicable rule is applied, and the "
    "process repeats until no rule changes the string, or a state is repeated (then the state before "
    "the repeated one is the answer). The string uses only the letters a, b and c. The solution is "
    "the final string.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with your actual rules, string and final string. The placeholders "
    "do not prescribe particular values or a fixed number of rules:\n\n"
    '<problem>\n{{"rules": ["rule 1", "rule 2", ...], "string": "s"}}\n</problem>\n'
    "<solution>\nfinal_string\n</solution>\n\n"
    "Write the problem as valid JSON and the final string on a single line. Do not include "
    "reasoning, explanations, Markdown fences, LaTeX or text outside these two blocks."
)
SM_BANK = ("Use only rules from the following list, copied word for word (any number of them, in any "
           "order):\n{bank}\n\n")

# sgs.tasks.LCM_CONJ_PROMPT with "two same-digit integers" mapped onto RG lcm's list of integers.
LCM_CONJ_PROMPT = (
    "I am learning to compute the least common multiple (LCM) of a list of positive "
    "integers. This is the task I ultimately want to solve. "
    "Here is one example LCM problem for reference:\n\n"
    "Numbers: {numbers}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier LCM problem. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler LCM problem and its solution. "
    "Use 2-5 integers. Each integer must have at least two digits and must NOT be an "
    "obvious canonical example (such as a power of 10, a number made of "
    "one repeated digit, or one integer that divides another). The "
    "solution must be the exact least common multiple of all the integers.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with actual integers. The placeholders do not prescribe a fixed number of integers:\n\n"
    '<problem>\n{{"numbers": [a, b, ...]}}\n</problem>\n'
    "<solution>\nlcm\n</solution>\n\n"
    "Write each integer using digits only, with no commas, spaces or other "
    "separators. Do not include reasoning, explanations, Markdown fences, "
    "LaTeX, or any text outside these two blocks."
)

SM_TARGET = "Use exactly {n} rule(s) and a string of exactly {L} characters.\n\n"
LCM_TARGET = "Use exactly {n} numbers, and make the largest number have exactly {d} digits.\n\n"
# String manipulation: (num_rules, string length) — L0..L19; L19 = RG global level 3 max.
SM_LEVELS = [(1, 25), (2, 50), (3, 75), (4, 100), (5, 125),
             (6, 150), (7, 175), (8, 200), (9, 225), (10, 250),
             (11, 275), (12, 300), (13, 325), (14, 350), (15, 375),
             (16, 400), (17, 425), (18, 450), (19, 475), (20, 500)]
# LCM: (num_numbers, digits of the largest number) — L0..L19; L18-L19 ~ RG global level 3 (5 numbers <= 100000).
LCM_LEVELS = [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6),
              (3, 2), (3, 3), (3, 4), (3, 5), (3, 6),
              (4, 2), (4, 3), (4, 4), (4, 5), (4, 6),
              (5, 2), (5, 3), (5, 4), (5, 5), (5, 6)]

SM_DS = create_dataset("string_manipulation", size=1)
SM_RULES = dict(SM_DS.rules)
LCM_DS = create_dataset("lcm", size=1)


def with_target(prompt, sentence):
    assert prompt.count(_RETURN) == 1
    return prompt.replace(_RETURN, sentence + _RETURN)


def norm(rule):
    rule = re.sub(r"[\"\u2018\u2019\u201c\u201d`]", "'", rule.lower())
    return " ".join(rule.split()).rstrip(".")


SM_NORM = {norm(t): t for t in SM_RULES}


def last_json(text):
    blocks = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
    try:
        return json.loads(blocks[-1])
    except (IndexError, ValueError):
        return None


def solution(text):
    sols = _SOLUTION_RE.findall(text)
    return sols[-1].strip() if sols else None


class StringManipulation:
    variants = ("free", "bank")

    @staticmethod
    def seed_rows(n, seed):
        c = create_curriculum("string_manipulation")
        c.set_global_level(3)
        ds = create_dataset("string_manipulation", **vars(c.generate_configuration({"seed": seed, "size": n})))
        return [{"rules": ds[i]["metadata"]["selected_rules"], "string": ds[i]["metadata"]["string"]}
                for i in range(n)]

    @staticmethod
    def conj_messages(p, variant, target):
        bank = SM_BANK.format(bank="\n".join(f"- {t}" for t in SM_RULES)) if variant == "bank" else ""
        text = SM_CONJ_PROMPT.format(rules="\n".join(f"{i}. {r}" for i, r in enumerate(p["rules"], 1)),
                                     string=p["string"], bank=bank)
        if target is not None:
            n, L = SM_LEVELS[target]
            text = with_target(text, SM_TARGET.format(n=n, L=L))
        return user_msg(text)

    @staticmethod
    def check(text, target):
        row = last_json(text)
        try:
            rules, s = row["rules"], row["string"]
        except (TypeError, KeyError):
            return {"problem": None}
        if not (isinstance(s, str) and s and set(s) <= set("abc") and isinstance(rules, list) and rules
                and all(isinstance(r, str) for r in rules) and len(set(rules)) == len(rules)):
            return {"problem": None}
        match = ["exact" if r in SM_RULES else "norm" if norm(r) in SM_NORM else None for r in rules]
        out = {"problem": {"rules": rules, "string": s}, "rule_match": match,
               "all_exact": all(m == "exact" for m in match), "verifiable": all(match),
               "level": next((l for l, (n, L) in enumerate(SM_LEVELS) if len(rules) <= n and len(s) <= L), None),
               "on_target": target is not None and (len(rules), len(s)) == SM_LEVELS[target]}
        if out["verifiable"]:
            canon = [r if r in SM_RULES else SM_NORM[norm(r)] for r in rules]
            states = SM_DS._get_all_transforms(s, [(t, SM_RULES[t]) for t in canon])
            gold = states[-1]
            out.update(gold=gold, steps=len(states) - 1, size=len(states) - 1,
                       rg_score=SM_DS.score_answer(gold, {"answer": gold}), own_ok=solution(text) == gold)
        return out


class LCM:
    variants = ("free",)

    @staticmethod
    def seed_rows(n, seed):
        c = create_curriculum("lcm")
        c.set_global_level(3)
        ds = create_dataset("lcm", **vars(c.generate_configuration({"seed": seed, "size": n})))
        return [{"numbers": ds[i]["metadata"]["numbers"]} for i in range(n)]

    @staticmethod
    def conj_messages(p, variant, target):
        text = LCM_CONJ_PROMPT.format(numbers=", ".join(map(str, p["numbers"])))
        if target is not None:
            n, d = LCM_LEVELS[target]
            text = with_target(text, LCM_TARGET.format(n=n, d=d))
        return user_msg(text)

    @staticmethod
    def check(text, target):
        row = last_json(text)
        nums = row.get("numbers") if isinstance(row, dict) else None
        if not (isinstance(nums, list) and 2 <= len(nums) <= 5 and all(type(x) is int and x >= 1 for x in nums)):
            return {"problem": None}
        gold = str(math.lcm(*nums))
        dig = len(str(max(nums)))
        return {"problem": {"numbers": nums}, "verifiable": True, "gold": gold, "size": len(gold),
                "rg_score": LCM_DS.score_answer(gold, {"answer": gold}), "own_ok": solution(text) == gold,
                "level": next((l for l, (n, d) in enumerate(LCM_LEVELS) if len(nums) <= n and dig <= d), None),
                "on_target": target is not None and (len(nums), dig) == LCM_LEVELS[target]}


TASKS = {"string_manipulation": StringManipulation, "lcm": LCM}
LEVELS = {"string_manipulation": SM_LEVELS, "lcm": LCM_LEVELS}
TARGETS = {t: [None, *range(len(lv))] for t, lv in LEVELS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--tasks", default="string_manipulation,lcm")
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--n-conj", type=int, default=4, help="samples per (seed, variant, target)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/rg_easier/qwen3-4b"))
    ap.add_argument("--print-prompts", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    seeds = {t: TASKS[t].seed_rows(args.n_seeds, args.seed) for t in args.tasks.split(",")}
    if args.print_prompts:
        for t, ss in seeds.items():
            for v in TASKS[t].variants:
                for tg in (None, 0, len(LEVELS[t]) - 1):
                    print(f"===== {t} / {v} / target {tg} =====\n{render(TASKS[t].conj_messages(ss[0], v, tg))}")
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192, seed=args.seed,
              gpu_memory_utilization=0.85, enable_prefix_caching=True)
    sp = SamplingParams(n=args.n_conj, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for t, ss in seeds.items():
        reqs = [(i, v, tg) for i in range(len(ss)) for v in TASKS[t].variants for tg in TARGETS[t]]
        outs = llm.generate([render(TASKS[t].conj_messages(ss[i], v, tg)) for i, v, tg in reqs], sp)
        for (i, v, tg), req in zip(reqs, outs):
            for o in req.outputs:
                rows.append({"task": t, "seed_idx": i, "variant": v, "target": tg, "text": o.text,
                             "finish": o.finish_reason, **TASKS[t].check(o.text, tg)})
    with open(args.out_dir / "conjectures.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    pct = lambda a, b: round(100 * a / b, 1) if b else None
    summary = []
    for t in seeds:
        for v in TASKS[t].variants:
            for tg in TARGETS[t]:
                g = [r for r in rows if r["task"] == t and r["variant"] == v and r["target"] == tg]
                ok = [r for r in g if r["problem"]]
                ver = [r for r in ok if r["verifiable"]]
                sizes = [r["size"] for r in ver]
                summary.append({
                    "task": t, "variant": v, "target": "open" if tg is None else f"L{tg}", "n": len(g),
                    "parse%": pct(len(ok), len(g)),
                    "all_exact%": pct(sum(r.get("all_exact", True) for r in ok), len(g)),
                    "verifiable%": pct(len(ver), len(g)),
                    "rg_scorable%": pct(sum(r["rg_score"] == 1.0 for r in ver), len(ver)),
                    "own_ok%": pct(sum(r["own_ok"] for r in ver), len(ver)),
                    "on_target%": pct(sum(r["on_target"] for r in ok), len(g)) if tg is not None else None,
                    "level_dist": "/".join(str(sum(r["level"] == l for r in ok)) for l in (*range(len(LEVELS[t])), None)),
                    "size_med": statistics.median(sizes) if sizes else None,  # sm: steps, lcm: gold digits
                    "size_max": max(sizes) if sizes else None,
                    "trunc%": pct(sum(r["finish"] == "length" for r in g), len(g))})
    with open(args.out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    cols = list(summary[0])
    print("\n" + "  ".join(f"{c:>12}" for c in cols))
    for s in summary:
        print("  ".join(f"{str(s[c]):>12}" for c in cols))
    print(f"[saved] {args.out_dir}/conjectures.jsonl, summary.csv")


if __name__ == "__main__":
    main()
