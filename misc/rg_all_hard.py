"""Hardest Reasoning Gym tasks from misc.rg_all_benchmark shards: pass@8 = 0 at the hardest level.

Writes to <out-dir>:
    levels.csv       task, level, n, pass@1 (%), pass@8 (%), pass@8=0 (% problems), truncated (% samples)
    hard_tasks.csv   tasks whose hardest evaluated level has pass@8 = 0 on every problem, ranked by
                     first_zero_level = lowest level from which pass@8 stays 0 (earlier = harder)

Usage:
    python -m misc.rg_all_hard --data /n/netscratch/dam_lab/Lab/nnayak1/rg_all/Qwen_Qwen3-4B \
        --out-dir files/results/rg_all/Qwen3-4B
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="dir with shard_XX.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(args.data.glob("shard_*.jsonl")):
        with open(path) as f:
            for r in map(json.loads, f):
                rows.append({"task": r["task"], "level": r["level"], "pass1": r["pass1"], "pass8": r["pass8"],
                             "truncated": sum(x == "length" for x in r["finish_reasons"]) / len(r["finish_reasons"])})
    df = pd.DataFrame(rows)
    lv = df.groupby(["task", "level"]).agg(n=("pass1", "size"), pass1=("pass1", "mean"), pass8=("pass8", "mean"),
                                           truncated=("truncated", "mean")).reset_index()
    lv["zero8"] = 1 - lv.pass8
    out = lv.rename(columns={"pass1": "pass@1", "pass8": "pass@8", "zero8": "pass@8=0"})
    for c in ["pass@1", "pass@8", "pass@8=0", "truncated"]:
        out[c] = (100 * out[c]).round(1)
    out.to_csv(args.out_dir / "levels.csv", index=False)

    hard = []
    for task, d in lv.sort_values("level").groupby("task"):
        if d.pass8.iloc[-1] > 0:
            continue
        nz = d[d.pass8 > 0]
        first = d.level[d.level > nz.level.max()].min() if len(nz) else d.level.min()
        hard.append({"task": task, "first_zero_level": int(first), "max_level": int(d.level.max()),
                     "num_levels": len(d), "zero_levels": int((d.pass8 == 0).sum()),
                     "mean_pass@1": round(100 * d.pass1.mean(), 1)})
    hard = pd.DataFrame(hard, columns=["task", "first_zero_level", "max_level", "num_levels", "zero_levels",
                                       "mean_pass@1"]).sort_values(["first_zero_level", "mean_pass@1", "task"])
    hard.to_csv(args.out_dir / "hard_tasks.csv", index=False)
    print(f"{len(hard)}/{lv.task.nunique()} tasks with pass@8 = 0 at their hardest level:")
    print(hard.to_string(index=False))
    print(f"[saved] {args.out_dir}/levels.csv, hard_tasks.csv")


if __name__ == "__main__":
    main()
