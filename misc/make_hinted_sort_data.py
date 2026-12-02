"""Build a hinted sorting train set from an L128 sorting jsonl.

Half the rows (seeded random split) stay plain (k=0, hint=""). The other half
get a hint revealing the first K sorted values, with K cycled round-robin over
range(step, 128, step). Output rows: {list, sorted, k, hint}, shuffled.

Usage:
    python -m misc.make_hinted_sort_data --step 4
    python -m misc.make_hinted_sort_data --step 8
"""

import argparse
import json
import random
from pathlib import Path


def render_hint(gold, k):
    """Copied from misc/sort_hint_calibrate.render_hint (that module imports vllm)."""
    if not k:
        return ""
    L = len(gold)
    return (f"The {k} smallest numbers, in ascending order, are: "
            f"{', '.join(map(str, gold[:k]))}.\n"
            f"They are only the first {k} of the {L} numbers. Your answer must "
            f"contain all {L} numbers: these {k}, followed by the remaining "
            f"{L - k} numbers in ascending order, in a single \\boxed{{[...]}}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/sorting/sorting_1000_L128.jsonl"))
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or args.src.with_name(f"{args.src.stem}_hint_step{args.step}.jsonl")

    rows = [json.loads(l) for l in args.src.open()]
    L = len(rows[0]["list"])
    ks = list(range(args.step, L, args.step))

    rng = random.Random(args.seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    half = len(rows) // 2
    plain, hinted = idx[:half], idx[half:]

    out_rows = [{"list": rows[i]["list"], "sorted": rows[i]["sorted"], "k": 0, "hint": ""}
                for i in plain]
    for j, i in enumerate(hinted):
        k = ks[j % len(ks)]
        out_rows.append({"list": rows[i]["list"], "sorted": rows[i]["sorted"],
                         "k": k, "hint": render_hint(rows[i]["sorted"], k)})
    rng.shuffle(out_rows)

    with out.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out_rows)} rows ({len(plain)} plain, {len(hinted)} hinted, "
          f"K in {ks[0]}..{ks[-1]} step {args.step}) to {out}")


if __name__ == "__main__":
    main()
