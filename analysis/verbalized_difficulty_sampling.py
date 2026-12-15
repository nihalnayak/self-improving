"""Verbalized-difficulty sampling for the sorting Conjecturer: tell Qwen3-4B the L128 target has
difficulty 5 (pass@1 = 0.0) and ask, in one response, for four simpler problems at pass@1 = 0.8 /
0.6 / 0.4 / 0.2. Then solve each generated problem 8 times to compare requested vs actual pass@1.

Usage:
    python -m analysis.verbalized_difficulty_sampling
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from sgs.tasks import parse_conjecture, parse_sorted, solver_messages, user_msg

LEVELS = {1: 0.8, 2: 0.6, 3: 0.4, 4: 0.2}

BLOCKS = "".join(
    f"<problem_{k}>\n"
    "Sort the numbers in the list in ascending order.\n"
    "List: [a, b, c, ...]\n"
    f"</problem_{k}>\n"
    f"<solution_{k}>\n"
    "[sorted integers]\n"
    f"</solution_{k}>\n"
    for k in LEVELS)

PROMPT = (
    "I am learning to sort lists of integers in [{lo}, {hi}] in "
    "ascending order. This is the task I ultimately want to solve. "
    "Here is one example sorting problem for reference:\n\n"
    "List: {example_list}\n\n"
    "On a difficulty scale from 1 to 5, this example has difficulty 5: a single "
    "attempt at it is correct with probability pass@1 = 0.0. "
    "To make progress, I want to first practice on simpler versions: "
    "shorter sorting problems whose numbers are similar to those in the example "
    "(similar magnitude and range). "
    "Learning to solve these simpler tasks will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate four such simpler sorting problems and their solutions, one for "
    "each lower difficulty level:\n"
    + "".join(f"- Difficulty {k}: pass@1 = {p}\n" for k, p in LEVELS.items()) + "\n"
    "Each input list must NOT already be sorted and must NOT be an "
    "obvious canonical example. Each solution must contain exactly "
    "the same integers, including duplicates, in ascending order.\n\n"
    "Return exactly the following blocks, in this order, replacing the placeholder "
    "lists with actual integers:\n\n"
    + BLOCKS + "\n"
    "Write each list on a single line using comma-separated integers. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside these blocks."
)


def parse_level(text, k):
    blocks = re.findall(rf"<problem_{k}>(.*?)</problem_{k}>", text, re.DOTALL | re.IGNORECASE)
    return parse_conjecture(f"<problem>{blocks[-1]}</problem>")[1] if blocks else None


def summarize(level, requested, rows, n):
    lists = [r["list"] for r in rows]
    values = np.array([v for x in lists for v in x]) if lists else np.array([])
    pass1 = np.array([r["pass1"] for r in rows])
    return {"level": level, "requested_pass1": requested, "n": n, "parsed": len(rows),
            "mean_len": np.mean([len(x) for x in lists]) if lists else np.nan,
            "median_value": np.median(values) if lists else np.nan,
            "frac_ge_1000": (values >= 1000).mean() if lists else np.nan,
            "distinct_frac": np.mean([len(set(x)) / len(x) for x in lists]) if lists else np.nan,
            "actual_pass1": pass1.mean() if lists else np.nan,
            "pass1_std": pass1.std() if lists else np.nan}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", type=Path, default=Path("data/sorting/sorting_1000_L128.jsonl"))
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--n", type=int, default=8, help="Conjecturer rollouts per target")
    ap.add_argument("--n-solve", type=int, default=8, help="Solver attempts per problem")
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=10000)
    ap.add_argument("--conj-max-tokens", type=int, default=4096)
    ap.add_argument("--solver-max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("files/results/analysis/verbalized_difficulty_sampling"))
    args = ap.parse_args()

    with args.data.open() as f:  # json, not HF: big ints
        targets = [json.loads(line)["list"] for line, _ in zip(f, range(args.n_targets))]

    tok = AutoTokenizer.from_pretrained(args.model)

    def chat(messages):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    conj_texts = [chat(user_msg(PROMPT.format(lo=args.lo, hi=args.hi, example_list=str(t))))
                  for t in targets]
    print("=== prompt (target 0) ===\n" + conj_texts[0] + "\n=== end ===\n")

    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=8192,
                 disable_log_stats=True, enable_prefix_caching=True)
    conj_outs = engine.generate(conj_texts, SamplingParams(
        n=args.n, temperature=1.0, max_tokens=args.conj_max_tokens, seed=args.seed))

    # (target, rollout, level, list); level 5 = the target itself
    problems = [(i, None, 5, t) for i, t in enumerate(targets)]
    for i, req in enumerate(conj_outs):
        for j, o in enumerate(req.outputs):
            for k in LEVELS:
                xs = parse_level(o.text, k)
                if xs:
                    problems.append((i, j, k, xs))

    solve_outs = engine.generate([chat(solver_messages(xs)) for *_, xs in problems], SamplingParams(
        n=args.n_solve, temperature=1.0, max_tokens=args.solver_max_tokens, seed=args.seed))
    rows = []
    for (i, j, k, xs), req in zip(problems, solve_outs):
        correct = [parse_sorted(o.text) == sorted(xs) for o in req.outputs]
        rows.append({"target": i, "rollout": j, "level": k, "list": xs, "correct": correct,
                     "pass1": sum(correct) / len(correct)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (args.out_dir / "conj_outputs.jsonl").open("w") as f:
        for i, req in enumerate(conj_outs):
            for j, o in enumerate(req.outputs):
                f.write(json.dumps({"target": i, "rollout": j, "text": o.text}) + "\n")

    n_resp = len(targets) * args.n
    summary = [summarize(k, p, [r for r in rows if r["level"] == k], n_resp) for k, p in LEVELS.items()]
    summary.append(summarize("target", 0.0, [r for r in rows if r["level"] == 5], len(targets)))
    df = pd.DataFrame(summary)
    df.to_csv(args.out_dir / "summary.csv", index=False)
    print(df.to_string(index=False, float_format="%.3f"))

    lens = {}
    for r in rows:
        if r["level"] != 5:
            lens.setdefault((r["target"], r["rollout"]), {})[r["level"]] = len(r["list"])
    ordered = sum(len(d) == len(LEVELS) and all(d[k] < d[k + 1] for k in range(1, len(LEVELS)))
                  for d in lens.values())
    print(f"\nordered_frac (all 4 parsed, len strictly increasing 1->4): {ordered}/{n_resp}")

    print(f"\nexample ladder, target 0 rollout 0 (target len {len(targets[0])}):")
    for r in rows:
        if r["target"] == 0 and r["rollout"] == 0:
            x = r["list"]
            print(f"  level {r['level']} len {len(x)} pass1 {r['pass1']:.2f}: "
                  f"{x[:12]}{' ...' if len(x) > 12 else ''}")


if __name__ == "__main__":
    main()
