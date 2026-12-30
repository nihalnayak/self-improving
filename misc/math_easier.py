"""Easier variants of MATH problems Qwen3-4B never solves (pass@128 = 0), at controlled difficulty.

Stages (run in order, same --out-dir):
    generate  Qwen3.6-27B writes easier versions under 3 prompting styles:
                single : one call per (seed, X), X in 1..9, original = 10
                all9   : one call per seed, levels 1..9 in one response, original = 10
                all4   : one call per seed, levels 1..4 in one response, original = 5
                pr_band / pr_subtopic (--styles): one call per (seed, target pass rate 0.8/0.6/0.4/0.2)
                         with 4 MATH examples labelled with their Qwen3-4B pass rate, from the target
                         band (any subject) / one per band from the seed's subject
              -> gen_raw.jsonl (every response + parse_ok), synthetic.jsonl (parsed problems)
    solve     Qwen3.6-27B solves each synthetic problem 8x; majority-vote boxed answer is the label
              -> synthetic_solved.jsonl (+ answer, agree)
    eval      Qwen3-4B pass@128 with the exact misc.build_fail128 setup (thinking off, T=1,
              max_tokens 32768) -> eval.jsonl (+ n_ok, n_trunc, n_samples)

All stages run in the training env ($PYTHON).

Usage:
    $PYTHON -m misc.math_easier --stage generate --print-prompts
    $PYTHON -m misc.math_easier --stage generate
    $PYTHON -m misc.math_easier --stage solve
    $PYTHON -m misc.math_easier --stage eval
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

POOL_GLOB = "files/results/math_pass_rates/qwen3-4b-32k/*/per_problem.jsonl"

SINGLE_TEMPLATE = (
    "Here is a competition math problem. On a difficulty scale from 1 (very easy) to 10, "
    "this problem is rated 10.\n\n"
    "<original>\n{problem}\n</original>\n\n"
    "Write a new, self-contained problem on the same topic and built on the same core idea, "
    "but at difficulty {level} out of 10. The problem must have a single, verifiable final "
    "answer (a number or a short expression). Do not include the answer or a solution.\n\n"
    "Output only the new problem inside tags, exactly like this:\n"
    "<problem>\n...\n</problem>"
)

MULTI_TEMPLATE = (
    "Here is a competition math problem. On a difficulty scale from 1 (very easy) to {top}, "
    "this problem is rated {top}.\n\n"
    "<original>\n{problem}\n</original>\n\n"
    "Write {n} new, self-contained problems on the same topic and built on the same core idea, "
    "one for each difficulty level 1, 2, ..., {n} out of {top}. Each level must be strictly "
    "harder than the one before it and easier than the original. Every problem must have a "
    "single, verifiable final answer (a number or a short expression). Do not include answers "
    "or solutions.\n\n"
    "Output only the problems inside tags, exactly like this:\n"
    "{tags}"
)

# Pass-rate styles: real MATH problems labelled with their measured Qwen3-4B pass rate as examples.
PASSRATE_TEMPLATE = (
    "Here is a competition math problem. A student model solves it 0% of the time.\n\n"
    "<original>\n{problem}\n</original>\n\n"
    "For reference, here are other competition math problems, each with the percentage of "
    "attempts the same student model solves:\n\n"
    "{examples}\n\n"
    "Write a new, self-contained problem on the same topic and built on the same core idea as "
    "the original, that the student would solve about {target}% of the time. The problem must "
    "have a single, verifiable final answer (a number or a short expression). Do not include "
    "the answer or a solution.\n\n"
    "Output only the new problem inside tags, exactly like this:\n"
    "<problem>\n...\n</problem>"
)

STYLES = {"single": 10, "all9": 10, "all4": 5}  # style -> difficulty of the original
PR_STYLES = ("pr_band", "pr_subtopic")  # pr_band: 4 examples at the target band, any subject;
PR_TARGETS = (0.8, 0.6, 0.4, 0.2)        # pr_subtopic: one example per band, seed's subject


def load_pool() -> list[dict]:
    pool = []
    for path in sorted(Path().glob(POOL_GLOB)):
        pool += list(map(json.loads, path.open()))
    return sorted(pool, key=lambda r: r["qid"])


def load_seeds(n: int, seed: int) -> list[dict]:
    pool = [r for r in load_pool() if r["n_ok"] == 0]
    print(f"[seeds] pool={len(pool)} (pass@128=0, train+test)  sampling {n}")
    return random.Random(seed).sample(pool, n)


def pick_examples(pool: list[dict], s: dict, style: str, target: float, seed: int) -> list[dict]:
    """4 solved-sometimes problems (not the seed), in descending pass rate. Bands are open
    intervals target +- 0.1, so neighbouring bands never share a problem."""
    rate = lambda r: r["n_ok"] / r["n_samples"]
    band = lambda r, p: abs(rate(r) - p) < 0.1
    cands = [r for r in pool if r["n_ok"] > 0 and r["qid"] != s["qid"]]
    if style == "pr_band":
        rng = random.Random(f"{seed}-{s['qid']}-{style}-{target}")
        ex = rng.sample([r for r in cands if band(r, target)], 4)
    else:  # fixed per seed: only the requested target changes between calls
        rng = random.Random(f"{seed}-{s['qid']}-{style}")
        ex = [rng.choice([r for r in cands if r["subject"] == s["subject"] and band(r, p)]) for p in PR_TARGETS]
    return sorted(ex, key=rate, reverse=True)


def build_requests(seeds: list[dict], styles: list[str], seed: int) -> list[dict]:
    """One request per LLM call: {style, seed_qid, levels, prompt} (+ target_pass, example_qids)."""
    pool = load_pool() if set(styles) & set(PR_STYLES) else []
    reqs = []
    for s in seeds:
        for style in (st for st in PR_STYLES if st in styles):
            for p in PR_TARGETS:
                ex = pick_examples(pool, s, style, p, seed)
                examples = "\n\n".join(f'<example pass_rate="{round(100 * r["n_ok"] / r["n_samples"])}%">\n'
                                       f'{r["problem"]}\n</example>' for r in ex)
                reqs.append({"style": style, "seed_qid": s["qid"], "levels": [1], "target_pass": p,
                             "example_qids": [r["qid"] for r in ex],
                             "prompt": PASSRATE_TEMPLATE.format(problem=s["problem"], examples=examples,
                                                                target=round(100 * p))})
        if "single" in styles:
            for level in range(1, 10):
                reqs.append({"style": "single", "seed_qid": s["qid"], "levels": [level],
                             "prompt": SINGLE_TEMPLATE.format(problem=s["problem"], level=level)})
        for style in (st for st in ("all9", "all4") if st in styles):
            top = STYLES[style]
            levels = list(range(1, top))
            tags = "\n".join(f"<level_{k}>\n...\n</level_{k}>" for k in levels)
            reqs.append({"style": style, "seed_qid": s["qid"], "levels": levels,
                         "prompt": MULTI_TEMPLATE.format(problem=s["problem"], top=top,
                                                         n=len(levels), tags=tags)})
    return reqs


def strip_thinking(text: str) -> str:
    return text.rsplit("</think>", 1)[-1]


def parse_response(text: str, style: str, levels: list[int]) -> dict[int, str] | None:
    """{level: problem} or None if thinking never closed or any tag is missing/empty."""
    if "</think>" not in text:
        return None
    text = strip_thinking(text)
    tag = lambda k: "problem" if style in ("single", *PR_STYLES) else f"level_{k}"
    out = {}
    for k in levels:
        m = re.findall(rf"<{tag(k)}>(.*?)</{tag(k)}>", text, flags=re.S)
        if not m or not m[-1].strip():
            return None
        out[k] = m[-1].strip()
    return out


def gen_engine(args):
    from vllm import LLM
    return LLM(model=args.gen_model, dtype="bfloat16", max_model_len=args.gen_max_model_len,
               gpu_memory_utilization=0.9, enable_prefix_caching=True, disable_log_stats=True)


def gen_sampling(args, n: int):
    from vllm import SamplingParams
    # Qwen3.6-27B model card, thinking mode for general tasks.
    return SamplingParams(n=n, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                          max_tokens=args.gen_max_tokens, seed=args.seed)


def gen_chat(engine, prompts: list[str], sp, args):
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    return engine.chat(msgs, sp, chat_template_kwargs={"enable_thinking": True})


def stage_generate(args, out: Path):
    seeds = load_seeds(args.n_seeds, args.seed)
    styles = args.styles.split(",")
    reqs = build_requests(seeds, styles, args.seed)
    if args.print_prompts:
        for style in styles:
            r = next(r for r in reqs if r["style"] == style)
            print(f"\n===== {style} (levels {r['levels']}) =====\n{r['prompt']}")
        return
    engine = gen_engine(args)
    outs = gen_chat(engine, [r["prompt"] for r in reqs], gen_sampling(args, 1), args)
    seed_by_qid = {s["qid"]: s for s in seeds}
    n_ok = Counter()
    with open(out / "gen_raw.jsonl", "w") as f_raw, open(out / "synthetic.jsonl", "w") as f_syn:
        for r, o in zip(reqs, outs):
            text, finish = o.outputs[0].text, o.outputs[0].finish_reason
            parsed = parse_response(text, r["style"], r["levels"])
            n_ok[r["style"]] += parsed is not None
            f_raw.write(json.dumps({k: r[k] for k in ("style", "seed_qid", "levels", "target_pass",
                                                     "example_qids") if k in r}
                                   | {"parse_ok": parsed is not None, "finish": finish,
                                      "response": text}, ensure_ascii=False) + "\n")
            for level, problem in (parsed or {}).items():
                s = seed_by_qid[r["seed_qid"]]
                f_syn.write(json.dumps({"style": r["style"], "seed_qid": r["seed_qid"],
                                        "seed_subject": s["subject"], "seed_level": s["level"],
                                        "level": level, "orig_level": STYLES.get(r["style"]),
                                        "target_pass": r.get("target_pass"), "problem": problem}, ensure_ascii=False) + "\n")
    n_req = Counter(r["style"] for r in reqs)
    for style in styles:
        print(f"[generate] {style}: parsed {n_ok[style]}/{n_req[style]} responses")


def majority_answer(completions: list[str]) -> tuple[str | None, float]:
    """Cluster boxed answers by is_equiv; return (top answer, top-cluster size / n)."""
    from soar.verify import extract_boxed, is_equiv
    clusters: list[list[str]] = []
    for c in completions:
        a = extract_boxed(strip_thinking(c))
        if a is None:
            continue
        for cl in clusters:
            if is_equiv(cl[0], a):
                cl.append(a)
                break
        else:
            clusters.append([a])
    if not clusters:
        return None, 0.0
    top = max(clusters, key=len)
    return top[0], len(top) / len(completions)


def stage_solve(args, out: Path):
    rows = [json.loads(l) for l in open(out / "synthetic.jsonl")]
    engine = gen_engine(args)
    prompts = [f"{r['problem']}\n\nPlease reason step by step, and put your final answer "
               f"within \\boxed{{}}." for r in rows]
    outs = gen_chat(engine, prompts, gen_sampling(args, args.n_solve), args)
    with open(out / "synthetic_solved.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            r["answer"], r["agree"] = majority_answer([c.text for c in o.outputs])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ans = sum(r["answer"] is not None for r in rows)
    print(f"[solve] {n_ans}/{len(rows)} with a majority answer -> {out / 'synthetic_solved.jsonl'}")


def stage_eval(args, out: Path):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from soar.models import student_chat_prompt
    from soar.verify import success_math_answer

    rows = [r for r in map(json.loads, open(out / "synthetic_solved.jsonl"))
            if r["answer"] is not None]
    print(f"[eval] {len(rows)} problems with a majority answer")
    tok = AutoTokenizer.from_pretrained(args.eval_model)
    engine = LLM(model=args.eval_model, dtype="bfloat16", max_model_len=args.eval_max_model_len,
                 gpu_memory_utilization=0.9, enable_prefix_caching=True, disable_log_stats=True)
    # Identical to the files/scripts/misc/math_pass_rates.sbatch run that defined pass@128 = 0.
    sp = SamplingParams(n=128, temperature=1.0, top_p=1.0, max_tokens=args.eval_max_tokens, seed=42)
    outs = engine.generate([student_chat_prompt(tok, r["problem"]) for r in rows], sp)
    with open(out / "eval.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            r["n_ok"] = sum(success_math_answer(c.text, r["answer"]) for c in o.outputs)
            r["n_trunc"] = sum(c.finish_reason == "length" for c in o.outputs)
            r["n_samples"] = len(o.outputs)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[eval] wrote {out / 'eval.jsonl'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["generate", "solve", "eval"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/math_easier/qwen3.6-27b"))
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-model", default="Qwen/Qwen3.6-27B")
    ap.add_argument("--gen-max-tokens", type=int, default=32768)
    ap.add_argument("--gen-max-model-len", type=int, default=40960)
    ap.add_argument("--n-solve", type=int, default=8)
    ap.add_argument("--eval-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--eval-max-tokens", type=int, default=32768)
    ap.add_argument("--eval-max-model-len", type=int, default=34816)
    ap.add_argument("--styles", default="single,all9,all4", help=f"any of {list(STYLES) + list(PR_STYLES)}")
    ap.add_argument("--print-prompts", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    {"generate": stage_generate, "solve": stage_solve, "eval": stage_eval}[args.stage](args, args.out_dir)


if __name__ == "__main__":
    main()
