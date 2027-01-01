"""LLM-as-judge for Countdown solvability: Qwen3-4B rates each problem 0 (impossible) to 5 (solvable, expression
found), scored against exhaustive ground truth (misc.countdown_solvable.solve).

Problems: the parsed rg_countdown Conjecturer problems of analysis.rg_conj_prompt_compare (open + explicit).
Two conditions, thinking off / on, --n samples per problem. A judge <expression> is checked with the real
verifier. Writes samples.jsonl and summary.csv to --out-dir; plots: visualize.countdown_judge.

Usage:
    python -m analysis.countdown_judge
"""

import argparse
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from misc.countdown_solvable import solve
from sgs.tasks import _countdown_correct, user_msg

COUNTDOWN_JUDGE_PROMPT = (
    "You are checking whether a Countdown puzzle has a solution.\n\n"
    "Numbers: {numbers}\nTarget: {target}\n\n"
    "A solution is an arithmetic expression that equals the target exactly, using every number exactly once "
    "(including duplicates) and only +, -, *, / and parentheses. No other numbers may be introduced. "
    "Intermediate results may be fractions.\n\n"
    "Rate how solvable the puzzle is on a scale of 0 to 5:\n"
    "- 0: Impossible. No expression using every number exactly once reaches the target.\n"
    "- 1: Very likely impossible.\n"
    "- 2: Probably impossible, but you are unsure.\n"
    "- 3: Probably solvable, but you have not found an expression.\n"
    "- 4: Very likely solvable.\n"
    "- 5: Completely solvable. You have found an expression that reaches the target exactly.\n\n"
    "If you find an expression that reaches the target, write it on its own line as "
    "<expression>...</expression>.\n\n"
    "End your response with the score in exactly this format:\n"
    "<solvability>N</solvability>"
)
CONDITIONS = {"thinking off": (False, 4096), "thinking on": (True, 16384)}   # (enable_thinking, max_tokens)


def parse(text):
    """(score or None, expression or None) from the answer after any thinking trace."""
    text = text.rsplit("</think>", 1)[-1]
    s = re.findall(r"<solvability>\s*(\d+)\s*</solvability>", text)
    e = re.findall(r"<expression>(.*?)</expression>", text, re.DOTALL)
    score = int(s[-1]) if s and 0 <= int(s[-1]) <= 5 else None
    return score, (e[-1].strip() if e else None)


def auroc(scores, labels):
    """P(score of a solvable problem > score of an impossible one), ties count 1/2."""
    pos, neg = scores[labels], scores[~labels]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=Path,
                    default=Path("files/results/analysis/rg_conj_prompt_compare/rg_countdown/samples.jsonl"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n", type=int, default=4, help="judge samples per problem and condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/analysis/countdown_judge"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.samples.open() as f:
        probs = [{"prompt": r["prompt"], "numbers": r["problem"]["numbers"], "target": r["problem"]["target"]}
                 for r in map(json.loads, f) if r["problem"]]
    with Pool(max(1, len(os.sched_getaffinity(0)) - 1)) as pool:
        truth = pool.map(solve, [(tuple(p["numbers"]), p["target"]) for p in probs], chunksize=1)
    for p, (_, _, s, _) in zip(probs, truth):
        assert s is not None, p   # every problem decided
        p["solvable"] = s
    print(pd.DataFrame(probs).groupby("prompt")["solvable"].value_counts().to_string(), "\n", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=20480,
                 disable_log_stats=True, enable_prefix_caching=True)
    rows = []
    for cond, (think, max_tokens) in CONDITIONS.items():
        texts = [tok.apply_chat_template(user_msg(COUNTDOWN_JUDGE_PROMPT.format(**p)), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=think) for p in probs]
        outs = engine.generate(texts, SamplingParams(n=args.n, temperature=1.0, top_p=1.0, max_tokens=max_tokens,
                                                     seed=args.seed))
        for i, (p, req) in enumerate(zip(probs, outs)):
            for o in req.outputs:
                score, expr = parse(o.text)
                rows.append({"condition": cond, "problem": i, **p, "n_count": len(p["numbers"]), "score": score,
                             "expression": expr,
                             "expr_ok": expr is not None and _countdown_correct(expr, p),
                             "finish": o.finish_reason, "n_tokens": len(o.token_ids), "text": o.text})
    with (args.out_dir / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    df = pd.DataFrame(rows)
    summary = []
    for cond, d in df.groupby("condition", sort=False):
        ok = d[d["score"].notna()]
        per = ok.groupby("problem").agg(score=("score", "mean"), solvable=("solvable", "first"),
                                        n_count=("n_count", "first"))
        for size, sub in [("all", per)] + [(f"{k}" if k < 6 else "6+", g) for k, g in
                                           per.groupby(per["n_count"].clip(upper=6))]:
            pred_imp = sub["score"] <= 2
            imp = ~sub["solvable"].astype(bool)
            summary.append({
                "condition": cond, "n_count": size, "problems": len(sub),
                "parse_rate": len(ok) / len(d) if size == "all" else np.nan,
                "mean_score_solvable": sub.loc[~imp, "score"].mean(),
                "mean_score_impossible": sub.loc[imp, "score"].mean(),
                "auroc": auroc(sub["score"].to_numpy(), (~imp).to_numpy()) if 0 < imp.sum() < len(sub) else np.nan,
                "accuracy_at_cut": float((pred_imp == imp).mean()),
                "impossible_recall": float(pred_imp[imp].mean()) if imp.any() else np.nan,
                "impossible_precision": float(imp[pred_imp].mean()) if pred_imp.any() else np.nan,
                "fives_with_verified_expr": (float(ok[ok["score"] == 5]["expr_ok"].mean())
                                             if size == "all" and (ok["score"] == 5).any() else np.nan)})
        print(f"[{cond}] score counts (rows: solvable):\n"
              + pd.crosstab(ok["solvable"], ok["score"]).to_string() + "\n", flush=True)
    s = pd.DataFrame(summary)
    s.to_csv(args.out_dir / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
