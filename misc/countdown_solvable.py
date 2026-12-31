"""Exhaustively check whether Countdown tasks in sgs_easier outputs are solvable.

Usage: python -m misc.countdown_solvable --run-dir files/results/sgs_easier/qwen3-4b-countdown-l16
Reads eval.jsonl if present (seeds + conj, with solver oks), else conjectures.jsonl.
Writes <run-dir>/solvable.jsonl and prints a per-group table.
"""
import argparse
import json
import os
from collections import defaultdict
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

from sgs.tasks import _countdown_correct

MAX_STATES = 500_000  # give up -> solvable=None ("unknown"); only bites for large n with no solution


def solve(item):
    """Return (numbers, target, True/False/None, witness_expr)."""
    numbers, target = item
    seen, budget = set(), [MAX_STATES]

    def dfs(state):  # state: tuple of (Fraction, expr_str)
        if len(state) == 1:
            return state[0][1] if state[0][0] == target else None
        key = tuple(sorted(v for v, _ in state))
        if key in seen:
            return None
        seen.add(key)
        budget[0] -= 1
        if budget[0] < 0:
            raise TimeoutError
        for i in range(len(state)):
            for j in range(i + 1, len(state)):
                (a, ea), (b, eb) = state[i], state[j]
                rest = state[:i] + state[i + 1:j] + state[j + 1:]
                cands = [(a + b, f"({ea}+{eb})"), (a * b, f"({ea}*{eb})"),
                         (a - b, f"({ea}-{eb})"), (b - a, f"({eb}-{ea})")]
                if b:
                    cands.append((a / b, f"({ea}/{eb})"))
                if a:
                    cands.append((b / a, f"({eb}/{ea})"))
                for v, e in cands:
                    if (w := dfs(rest + ((v, e),))) is not None:
                        return w
        return None

    try:
        w = dfs(tuple((Fraction(n), str(n)) for n in numbers))
    except TimeoutError:
        return numbers, target, None, None
    if w is not None:  # witness must pass the real verifier
        assert _countdown_correct(w, {"numbers": list(numbers), "target": target}), w
    return numbers, target, w is not None, w


def load(run_dir):
    """Rows of {group, key, oks|None, own_ok|None}."""
    rows = []
    if (run_dir / "eval.jsonl").exists():
        for line in open(run_dir / "eval.jsonl"):
            r = json.loads(line)
            group = "seed" if r["kind"] == "seed" else ("open" if r["variant"] == "open" else f"L{r['target']}")
            p = r["problem"]
            rows.append({"group": group, "key": (tuple(p["numbers"]), p["target"]), "oks": r["oks"], "own_ok": None})
    else:
        for line in open(run_dir / "conjectures.jsonl"):
            r = json.loads(line)
            if r["problem"] is None:
                continue
            group = "open" if r["variant"] == "open" else f"L{r['target']}"
            p = r["problem"]
            rows.append({"group": group, "key": (tuple(p["numbers"]), p["target"]), "oks": None,
                         "own_ok": r["own_solution_ok"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()

    rows = load(args.run_dir)
    keys = sorted({r["key"] for r in rows})
    print(f"[solve] {len(rows)} rows, {len(keys)} unique problems", flush=True)
    with Pool(len(os.sched_getaffinity(0))) as pool:
        res = {(tuple(n), t): (s, w) for n, t, s, w in pool.imap_unordered(solve, keys, chunksize=4)}
    with open(args.run_dir / "solvable.jsonl", "w") as f:
        for (n, t), (s, w) in res.items():
            f.write(json.dumps({"numbers": list(n), "target": t, "solvable": s, "witness": w}) + "\n")

    for r in rows:  # a passing solver attempt or writer solution proves solvability
        s = res[r["key"]][0]
        assert not ((r["oks"] and any(r["oks"])) or r["own_ok"]) or s is not False, r

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    order = sorted(groups, key=lambda g: (g != "seed", g != "open", int(g[1:]) if g[0] == "L" else 0))
    has_oks = rows[0]["oks"] is not None
    pct = lambda a, b: f"{100 * a / b:.1f}" if b else "-"
    head = f"{'group':<8}{'n_prob':>7}{'solv%':>8}{'unsolv%':>9}{'unk%':>7}"
    head += f"{'pass@8':>8}{'p@8|solv':>10}" if has_oks else f"{'own_ok%':>9}"
    print("\n" + head)
    for g in order:
        rs = groups[g]
        st = [res[r["key"]][0] for r in rs]
        line = (f"{g:<8}{len(rs):>7}{pct(st.count(True), len(rs)):>8}{pct(st.count(False), len(rs)):>9}"
                f"{pct(st.count(None), len(rs)):>7}")
        if has_oks:
            solv = [r for r, s in zip(rs, st) if s]
            line += (f"{pct(sum(any(r['oks']) for r in rs), len(rs)):>8}"
                     f"{pct(sum(any(r['oks']) for r in solv), len(solv)):>10}")
        else:
            line += f"{pct(sum(r['own_ok'] for r in rs), len(rs)):>9}"
        print(line)
    print(f"\n[saved] {args.run_dir / 'solvable.jsonl'}")


if __name__ == "__main__":
    main()
