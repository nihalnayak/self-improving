"""Compare the SGS sorting Conjecturer prompt with a variant asking for a shorter problem in the
target's range, mixing 1- to 4-digit numbers without digit patterns ("new"), and with "calib": "new"
plus an exact list length N and a do-not-copy-the-example instruction (not enforced), and with
"calib_nopat": "calib" plus an explicit ban on patterned values, and with "calib_v1": "orig" plus only
the exact list length N (same N per rollout for all three). N is drawn per
rollout from the base Solver's calibration pass@1 p_L (k=8 on the 160-list calibration set) with
learnability weights p_L (1 - p_L). Metrics: distinct values per list, pooled distinct values, overlap
with the target, unique lists, fraction of patterned values (consecutive-digit runs like 123 / 987 /
890, repdigits like 11 / 555), fraction of lists with all of 1-4 digit lengths and, for calib, the
fraction with exactly N values; over 8 rollouts for each of 10 L128 targets.

Usage:
    python -m analysis.sort_conj_prompt_compare
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from sgs import eval_sort
from sgs.tasks import CONJ_PROMPT, TASKS, parse_conjecture, user_msg

OLD = "a shorter and easier sorting problem. "
NEW = ("a shorter sorting problem whose numbers are similar to those in the example "
       "(same range). Make the list diverse: mix 1-digit, 2-digit, 3-digit and 4-digit "
       "numbers in it. The numbers must look random, like the example's: "
       "do not use digit patterns such as consecutive digits (123, 456, 987, 890), "
       "repeated digits (11, 22, 555), or evenly spaced sequences (10, 20, 30 or 12, 23, 34). ")
# calib: {{n}} survives .format() as {n}, filled per rollout with the sampled length
CALIB = (NEW.replace("a shorter sorting problem whose numbers",
                     "a shorter sorting problem with a list of exactly {{n}} integers whose numbers")
         + "Do not copy the example: your list must not reuse the example's numbers or any run of them. ")
NOPAT = ("Patterned values are not allowed. No number may repeat one digit (11, 555, 7777), have digits "
         "that step up or down by one (123, 4567, 987, 890), or repeat a digit block (1212, 4545). "
         "Do not build the list from a sequence (101, 202, 303 or 12, 23, 34): choose every digit of every "
         "number independently at random. ")
CALIB_NOPAT = CALIB + NOPAT
# calib_v1: sgs_calib_len's v1 calib prompt (orig + exact length only)
CALIB_V1 = "a shorter and easier sorting problem with a list of exactly {{n}} integers. "
assert CONJ_PROMPT.count(OLD) == 1 and CALIB.count("{{n}}") == 1
PROMPTS = {"orig": CONJ_PROMPT, "new": CONJ_PROMPT.replace(OLD, NEW), "calib": CONJ_PROMPT.replace(OLD, CALIB),
           "calib_nopat": CONJ_PROMPT.replace(OLD, CALIB_NOPAT), "calib_v1": CONJ_PROMPT.replace(OLD, CALIB_V1)}
SAMPLED_N = ("calib", "calib_nopat", "calib_v1")   # one request per rollout with a sampled length; same lengths for all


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
        if rows[0]["n_req"] is not None:
            out["len_match"] = sum(len(r["list"]) == r["n_req"] for r in rows if r["list"]) / len(lists)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", type=Path, default=Path("data/sorting/sorting_1000_L128.jsonl"))
    ap.add_argument("--calib", default="data/sorting/sorting_calib_160_step8_seed2.jsonl")
    ap.add_argument("--calib-k", type=int, default=8, help="Solver samples per calibration list")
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=8192,
                 disable_log_stats=True, enable_prefix_caching=True)

    # calibration: base Solver pass@1 per length -> learnability weights p (1 - p)
    ev = eval_sort.parse_args(["--checkpoints", args.model, "--task", "sorting", "--n", str(args.calib_k)])
    _, crows = eval_sort.evaluate(engine, tok, TASKS["sorting"].load(args.calib), ev)
    calib = pd.DataFrame({"level": [r["level"] for r in crows],
                          "pass1": [np.mean(r["correct"]) for r in crows]}).groupby("level", as_index=False).mean()
    calib["weight"] = calib["pass1"] * (1 - calib["pass1"])
    calib["weight"] /= calib["weight"].sum()
    calib.to_csv(args.out_dir / "calib_pass1.csv", index=False)
    print(calib.to_string(index=False, float_format="%.3f") + "\n")

    # one request per (prompt, target); SAMPLED_N prompts: one request per rollout, each with its own sampled length
    rng = np.random.default_rng(args.seed)
    ns = [[int(n) for n in rng.choice(calib["level"], size=args.n, p=calib["weight"])] for _ in targets]
    keys = [(name, i, None) for name in PROMPTS if name not in SAMPLED_N for i in range(len(targets))]
    keys += [(name, i, n) for name in SAMPLED_N for i in range(len(targets)) for n in ns[i]]
    texts = [tok.apply_chat_template(
        user_msg(PROMPTS[name].format(lo=args.lo, hi=args.hi, example_list=str(targets[i])).replace("{n}", str(n))),
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for name, i, n in keys]
    for name in SAMPLED_N:
        j = next(j for j, k in enumerate(keys) if k[0] == name)
        print(f"=== {name} prompt (target 0, n={keys[j][2]}) ===\n" + texts[j] + "\n=== end ===\n")

    sps = [SamplingParams(n=args.n if n is None else 1, temperature=1.0, max_tokens=args.max_tokens,
                          seed=args.seed + j) for j, (_, _, n) in enumerate(keys)]
    outs = engine.generate(texts, sps)

    rows = []
    for (name, i, n), req in zip(keys, outs):
        for o in req.outputs:
            _, xs = parse_conjecture(o.text)
            rows.append({"prompt": name, "target": i, "n_req": n, "list": xs, "text": o.text,
                         "target_set": set(targets[i])})

    with (args.out_dir / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "target_set"}) + "\n")

    summary = [{"prompt": name, "target": "all", **metrics([r for r in rows if r["prompt"] == name])}
               for name in PROMPTS]
    per_target = [{"prompt": name, "target": i, **metrics([r for r in rows if (r["prompt"], r["target"]) == (name, i)])}
                  for name in PROMPTS for i in range(len(targets))]
    df = pd.DataFrame(summary + per_target)
    df.to_csv(args.out_dir / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False, float_format="%.3f"))
    print(f"\ntarget 0 (len {len(targets[0])}): {targets[0][:20]} ...")
    for name in PROMPTS:
        for r in [r for r in rows if r["prompt"] == name and r["target"] == 0][:2]:
            print(f"[{name}] {r['list']}")


if __name__ == "__main__":
    main()
