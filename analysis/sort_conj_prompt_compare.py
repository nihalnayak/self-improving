"""Compare the SGS sorting Conjecturer prompt with a variant asking for a shorter problem in the
target's range, mixing 1- to 4-digit numbers without digit patterns: distinct values per list, pooled
distinct values, overlap with the target, unique lists, fraction of patterned values (consecutive-digit
runs like 123 / 987 / 890, repdigits like 11 / 555) and fraction of lists with all of 1-4 digit
lengths, over 8 rollouts for each of 10 L128 targets.

Usage:
    python -m analysis.sort_conj_prompt_compare
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from sgs.tasks import CONJ_PROMPT, parse_conjecture, user_msg

OLD = "a shorter and easier sorting problem. "
NEW = ("a shorter sorting problem whose numbers are similar to those in the example "
       "(same range). Make the list diverse: mix 1-digit, 2-digit, 3-digit and 4-digit "
       "numbers in it. The numbers must look random, like the example's: "
       "do not use digit patterns such as consecutive digits (123, 456, 987, 890), "
       "repeated digits (11, 22, 555), or evenly spaced sequences (10, 20, 30 or 12, 23, 34). ")
assert CONJ_PROMPT.count(OLD) == 1
PROMPTS = {"orig": CONJ_PROMPT, "new": CONJ_PROMPT.replace(OLD, NEW)}


def patterned(v):
    """Consecutive-digit run (123, 987, 890; mod 10) or repdigit (11, 555), >= 2 digits."""
    d = [int(c) for c in str(abs(v))]
    steps = {(b - a) % 10 for a, b in zip(d, d[1:])}
    return len(d) >= 2 and (steps == {0} or (len(d) >= 3 and steps in ({1}, {9})))


def metrics(rows):
    lists = [r["list"] for r in rows if r["list"]]
    out = {"n": len(rows), "parsed": len(lists)}
    if lists:
        out |= {"mean_len": sum(map(len, lists)) / len(lists),
                "distinct_frac": sum(len(set(x)) / len(x) for x in lists) / len(lists),
                "pooled_distinct": len({v for x in lists for v in x}),
                "target_overlap": sum(sum(v in r["target_set"] for v in r["list"]) / len(r["list"])
                                      for r in rows if r["list"]) / len(lists),
                "unique_lists": len({tuple(x) for x in lists}),
                "patterned_frac": sum(patterned(v) for x in lists for v in x) / sum(map(len, lists)),
                "all_digit_lens": sum({len(str(abs(v))) for v in x} >= {1, 2, 3, 4} for x in lists) / len(lists)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", type=Path, default=Path("data/sorting/sorting_1000_L128.jsonl"))
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--n", type=int, default=8, help="rollouts per prompt")
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=10000)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/analysis/sort_conj_prompt_compare"))
    args = ap.parse_args()

    with args.data.open() as f:  # json, not HF: big ints
        targets = [json.loads(line)["list"] for line, _ in zip(f, range(args.n_targets))]

    tok = AutoTokenizer.from_pretrained(args.model)
    keys = [(name, i) for name in PROMPTS for i in range(len(targets))]
    texts = [tok.apply_chat_template(
        user_msg(PROMPTS[name].format(lo=args.lo, hi=args.hi, example_list=str(targets[i]))),
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for name, i in keys]
    print("=== new prompt (target 0) ===\n" + texts[len(targets)] + "\n=== end ===\n")

    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=4096,
                 disable_log_stats=True, enable_prefix_caching=True)
    sp = SamplingParams(n=args.n, temperature=1.0, max_tokens=args.max_tokens, seed=args.seed)
    outs = engine.generate(texts, sp)

    rows = []
    for (name, i), req in zip(keys, outs):
        for o in req.outputs:
            _, xs = parse_conjecture(o.text)
            rows.append({"prompt": name, "target": i, "list": xs, "text": o.text,
                         "target_set": set(targets[i])})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "target_set"}) + "\n")

    summary = [{"prompt": name, "target": "all", **metrics([r for r in rows if r["prompt"] == name])}
               for name in PROMPTS]
    per_target = [{"prompt": name, "target": i, **metrics([r for r in rows if (r["prompt"], r["target"]) == (name, i)])}
                  for name, i in keys]
    df = pd.DataFrame(summary + per_target)
    df.to_csv(args.out_dir / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False, float_format="%.3f"))
    print(f"\ntarget 0 (len {len(targets[0])}): {targets[0][:20]} ...")
    for name in PROMPTS:
        for r in [r for r in rows if r["prompt"] == name and r["target"] == 0][:2]:
            print(f"[{name}] {r['list']}")


if __name__ == "__main__":
    main()
