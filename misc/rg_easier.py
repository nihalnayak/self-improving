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

from sgs.tasks import (_PROBLEM_RE, LCM_ASK, LCM_LEVELS, LCM_TARGET, SM_ASK, SM_BANK, SM_CONJ_PROMPT, SM_LEVELS,
                       SM_TARGET, user_msg)
from sgs.tasks import RG_LCM_CONJ_PROMPT as LCM_CONJ_PROMPT
from sgs.tasks import sm_norm as norm

_SOLUTION_RE = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)

SM_DS = create_dataset("string_manipulation", size=1)
SM_RULES = dict(SM_DS.rules)
LCM_DS = create_dataset("lcm", size=1)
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
            text = text.replace(SM_ASK, SM_TARGET.format(n=n, L=L))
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
            text = text.replace(LCM_ASK, LCM_TARGET.format(n=n, d=d))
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
