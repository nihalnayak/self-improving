"""s1-style "Wait" consistency of the sorting Solver (Qwen3-4B, simple Solver prompt, thinking off) and its relation
to majority vote (MV).

Pass 1: k samples per list -> ans1. Pass 2: each sample is continued as prompt + gen1 + "\\n\\nWait"
(budget forcing, s1: arXiv 2501.19393) -> ans2, parsed from the continuation only (no answer there -> ans2 = ans1,
flagged no_new_answer). same = ans2 == ans1.

Reports, overall and per list length:
    sample level   pass@1 before/after, frac_same, % of the same ones that are correct / incorrect,
                   changed wrong->right / right->wrong, AUROC(same -> correct1)
    same vs. MV    agrees_mv1 = ans1 == MV of pass 1: 2x2 of same x agrees_mv1 (% of samples),
                   P(agrees_mv1 | same / changed), P(same | agrees / disagrees), phi
    problem / MV   accuracy of mv1 (pass 1), mv2 (pass 2), mv_stable (only samples with same);
                   AUROC vs. mv1 correctness of agree1, stable_frac, mv1_stable, agree1 x mv1_stable

Writes samples.jsonl, problems.jsonl, summary.csv to --out-dir.

Usage:
    python -m analysis.sort_wait_consistency
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from sgs.tasks import parse_sorted, solver_messages


def plurality(answers):
    """(mode, count / len(answers)) over non-None answers; (None, 0) if none."""
    votes = Counter(a for a in answers if a is not None)
    if not votes:
        return None, 0.0
    mode, count = votes.most_common(1)[0]
    return mode, count / len(answers)


def auroc(y, s):
    y = np.asarray(y, dtype=float)
    return float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float("nan")


def pct(x):
    return 100 * float(np.mean(x)) if len(x) else float("nan")


def stats(s, p):
    """Summary row for samples s and their problems p."""
    same, agr = s["same"].to_numpy(bool), s["agrees_mv1"].to_numpy(bool)
    c1, c2 = s["correct1"].to_numpy(bool), s["correct2"].to_numpy(bool)
    phi = float(np.corrcoef(same, agr)[0, 1]) if same.std() > 0 and agr.std() > 0 else float("nan")
    return {
        "n_samples": len(s), "n_problems": len(p),
        # sample level
        "pass1_before": pct(c1), "pass1_after": pct(c2), "same": pct(same),
        "same_correct": pct(c1[same]), "same_incorrect": 100 - pct(c1[same]),
        "changed_wrong_to_right": pct(~same & ~c1 & c2), "changed_right_to_wrong": pct(~same & c1 & ~c2),
        "no_new_answer": pct(s["no_new_answer"]), "auroc_same_correct1": auroc(c1, same),
        # same vs. agreeing with MV (2x2 as % of samples, then conditionals)
        "same&agree": pct(same & agr), "same&disagree": pct(same & ~agr),
        "changed&agree": pct(~same & agr), "changed&disagree": pct(~same & ~agr),
        "P(agree|same)": pct(agr[same]), "P(agree|changed)": pct(agr[~same]),
        "P(same|agree)": pct(same[agr]), "P(same|disagree)": pct(same[~agr]), "phi_same_agree": phi,
        # problem level / MV
        "mv1_acc": pct(p["mv1_correct"]), "mv2_acc": pct(p["mv2_correct"]), "mv_stable_acc": pct(p["mv_stable_correct"]),
        "auroc_agree1": auroc(p["mv1_correct"], p["agree1"]),
        "auroc_stable_frac": auroc(p["mv1_correct"], p["stable_frac"]),
        "auroc_mv1_stable": auroc(p["mv1_correct"], p["mv1_stable"]),
        "auroc_agree1_x_mv1_stable": auroc(p["mv1_correct"], p["agree1"] * p["mv1_stable"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", type=Path, default=Path("data/sorting/sorting_val_1600_step8.jsonl"))
    ap.add_argument("--k", type=int, default=8, help="pass-1 samples per list")
    ap.add_argument("--max-tokens", type=int, default=4096, help="per pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("files/results/analysis/sort_wait_consistency"))
    args = ap.parse_args()

    with args.data.open() as f:  # json, not HF: big ints
        lists = [json.loads(line)["list"] for line in f]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    engine = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=12288,
                 disable_log_stats=True, enable_prefix_caching=True)
    prompts = [tok.apply_chat_template(solver_messages(xs), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for xs in lists]

    outs1 = engine.generate(prompts, SamplingParams(n=args.k, temperature=1.0, max_tokens=args.max_tokens,
                                                    seed=args.seed))
    gens1 = [(i, o) for i, req in enumerate(outs1) for o in req.outputs]
    prompts2 = [prompts[i] + o.text + "\n\nWait" for i, o in gens1]
    print("=== pass-2 prompt (sample 0) ===\n" + prompts2[0] + "\n=== end ===\n", flush=True)
    outs2 = engine.generate(prompts2, SamplingParams(n=1, temperature=1.0, max_tokens=args.max_tokens,
                                                     seed=args.seed + 1))

    rows = []
    for (i, o1), req2 in zip(gens1, outs2):
        o2 = req2.outputs[0]
        a1, a2 = parse_sorted(o1.text), parse_sorted(o2.text)
        gold = sorted(lists[i])
        rows.append({"target": i, "level": len(lists[i]), "ans1": a1, "ans2": a2 if a2 is not None else a1,
                     "no_new_answer": a2 is None, "finish1": o1.finish_reason, "finish2": o2.finish_reason,
                     "gen1": o1.text, "gen2": o2.text})
        r = rows[-1]
        r["correct1"], r["correct2"], r["same"] = r["ans1"] == gold, r["ans2"] == gold, r["ans2"] == r["ans1"]

    s = pd.DataFrame(rows)
    probs = []
    for i, g in s.groupby("target", sort=True):
        key = lambda a: tuple(a) if a is not None else None   # hashable votes
        a1, a2 = [key(a) for a in g["ans1"]], [key(a) for a in g["ans2"]]
        mv1, agree1 = plurality(a1)
        mv2, agree2 = plurality(a2)
        mv_stable, _ = plurality([a for a, same in zip(a1, g["same"]) if same])
        mv1_votes = [same for a, same in zip(a1, g["same"]) if mv1 is not None and a == mv1]
        gold = tuple(sorted(lists[i]))
        s.loc[g.index, "agrees_mv1"] = [mv1 is not None and a == mv1 for a in a1]
        probs.append({"target": i, "level": len(lists[i]), "mv1": mv1, "agree1": agree1, "mv2": mv2, "agree2": agree2,
                      "mv_stable": mv_stable, "stable_frac": float(g["same"].mean()),
                      "mv1_stable": float(np.mean(mv1_votes)) if mv1_votes else 0.0,
                      "mv1_correct": mv1 == gold, "mv2_correct": mv2 == gold, "mv_stable_correct": mv_stable == gold})
    s["agrees_mv1"] = s["agrees_mv1"].astype(bool)
    p = pd.DataFrame(probs)

    s.to_json(args.out_dir / "samples.jsonl", orient="records", lines=True)
    p.to_json(args.out_dir / "problems.jsonl", orient="records", lines=True)
    summary = pd.DataFrame([{"level": "all", **stats(s, p)}]
                           + [{"level": L, **stats(s[s["level"] == L], p[p["level"] == L])}
                              for L in sorted(s["level"].unique())])
    summary.to_csv(args.out_dir / "summary.csv", index=False)

    pd.set_option("display.width", 250)
    groups = {"sample level": ["pass1_before", "pass1_after", "same", "same_correct", "same_incorrect",
                               "changed_wrong_to_right", "changed_right_to_wrong", "no_new_answer",
                               "auroc_same_correct1"],
              "same vs. agreeing with MV (%)": ["same&agree", "same&disagree", "changed&agree", "changed&disagree",
                                                "P(agree|same)", "P(agree|changed)", "P(same|agree)",
                                                "P(same|disagree)", "phi_same_agree"],
              "majority vote": ["mv1_acc", "mv2_acc", "mv_stable_acc", "auroc_agree1", "auroc_stable_frac",
                                "auroc_mv1_stable", "auroc_agree1_x_mv1_stable"]}
    for title, cols in groups.items():
        print(f"\n=== {title} ===\n" + summary[["level"] + cols].to_string(index=False, float_format="%.2f"))
    print(f"\nwrote {args.out_dir}/{{samples.jsonl,problems.jsonl,summary.csv}}")


if __name__ == "__main__":
    main()
