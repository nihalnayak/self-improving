"""RG curriculum tasks (rg_countdown, dice, rg_lcm, string_manipulation): data files, prompts, verifiers,
conjectures, SSP prompts and verl rewards.

    source env.sh && "$PYTHON" tests/test_rg_ladder.py
"""

import json
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

from _trace import REPO, benchmark_defs, row, run, show_prompt
from sgs.tasks import TASK_BY_SOURCE, TASKS, dice_prob, problem_key, sm_final

# task -> (val, train, calib) under data/<task>/
FILES = {t: (f"{t}_val_200.jsonl", f"{t}_1000_L4.jsonl", f"{t}_calib_{n}_ladder_seed2.jsonl")
         for t, n in (("rg_countdown", 130), ("dice", 90), ("rg_lcm", 200), ("string_manipulation", 200))}


def boxed(s):
    return "\\boxed{" + s + "}"


def conjecture(problem):
    return "<problem>" + json.dumps(problem) + "</problem><solution>x</solution>"


def rows(task, i):
    return [json.loads(line) for line in open(REPO / "data" / task / FILES[task][i])]


def gold_matches_rg(task, r):
    """Our gold answer agrees with RG's stored answer (`solution`) for the same problem."""
    if task == "rg_countdown":
        return TASKS[task].verify(boxed(r["solution"]), r)
    if task == "dice":
        return Fraction(r["solution"]) == dice_prob(r["dice"], r["threshold"])
    if task == "rg_lcm":
        return int(r["solution"]) == int(TASKS[task].answer(r))
    return r["solution"] == sm_final(r["rules"], r["string"])


def test_data_files():
    for task in FILES:
        val, train, calib = (rows(task, i) for i in range(3))
        n_cells = len(TASKS[task].ladder)
        print(f"{task}: val {Counter(r['level'] for r in val)}  train {Counter(r['level'] for r in train)}  "
              f"calib {len(calib)} rows / {n_cells} cells")
        assert Counter(r["level"] for r in val) == {g: 50 for g in (1, 2, 3, 4)}
        assert Counter(r["level"] for r in train) == {4: 1000}
        assert Counter(r["level"] for r in calib) == {c: 10 for c in range(1, n_cells + 1)}
        keys = [{problem_key({k: v for k, v in r.items() if k != "solution"}) for r in split}
                for split in (val, train, calib)]
        assert sum(map(len, keys)) == len(set().union(*keys)) == len(val) + len(train) + len(calib), \
            f"{task}: duplicate or overlapping problems"
        for split in (val, train, calib):
            assert all(gold_matches_rg(task, r) for r in split), f"{task}: RG answer disagrees with our gold"
            loaded = TASKS[task].load(REPO / "data" / task / FILES[task][0])
            assert len(loaded) == len(val) and "solution" not in loaded[0]


def test_prompts():
    for task, adapter in TASKS.items():
        if not hasattr(adapter, "ssp_messages"):
            continue
        p = adapter.load(REPO / "data" / task / FILES[task][1])[0]   # a train (level-4) target
        show_prompt(f"{task} Solver", adapter.solver_messages(p))
        show_prompt(f"{task} Conjecturer", adapter.conj_messages(p, 0, 10000))
        show_prompt(f"{task} SSP (ladder cell 1 of {len(adapter.ladder)})", adapter.ssp_messages(p, 1))
        last = adapter.ssp_messages(p, len(adapter.ladder))[0]["content"]
        print(f"--- {task} SSP last-cell sentence: "
              f"{last[:last.index('Return exactly')].rstrip().splitlines()[-1]!r}")
        statement, _ = adapter.conjecture(conjecture(CONJ_OK[task][0]))
        show_prompt(f"{task} Guide", adapter.guide_messages(p, statement))


def test_solver_checking():
    sm = {"rules": ["If the string prefix is 'ab', replace it with 'ca'."], "string": "abab", "level": 1}
    cases = {
        "rg_countdown": [({"numbers": [2, 3, 4], "target": 20, "level": 1}, "(2 + 3) * 4", True),
                         ({"numbers": [2, 3, 4], "target": 20, "level": 1}, "4 * 5", False)],
        "dice": [({"dice": [2, 2], "threshold": 3, "level": 1}, "3/4", True),
                 ({"dice": [2, 2], "threshold": 3, "level": 1}, "\\frac{3}{4}", True),
                 ({"dice": [2, 2], "threshold": 3, "level": 1}, "6/8", True),
                 ({"dice": [2, 2], "threshold": 3, "level": 1}, "1/4", False)],
        "rg_lcm": [({"numbers": [4, 6, 10], "level": 1}, "60", True),
                   ({"numbers": [4, 6, 10], "level": 1}, "120", False)],
        "string_manipulation": [(sm, sm_final(sm["rules"], sm["string"]), True), (sm, "abab", False)],
    }
    for task, examples in cases.items():
        adapter = TASKS[task]
        for p, answer, expected in examples:
            text = "work... " + boxed(answer)
            ok = adapter.verify(text, p)
            row(f"{task} {answer}", text, str(adapter.parse(text)), ok)
            assert ok == expected == adapter.check(text, adapter.answer(p)), (task, answer)
    assert sm_final(sm["rules"], sm["string"]) == "caab"   # abab -> caab, then no rule applies


# task -> (valid conjecture with its ladder level, conjectures that must be rejected)
CONJ_OK = {
    "rg_countdown": ({"numbers": [5, 50, 150], "target": 400}, 5),   # 150 > 100: first cell with values <= 200
    "dice": ({"dice": [20, 6, 4], "threshold": 15}, 2),
    "rg_lcm": ({"numbers": [12, 18, 345]}, 7),
    "string_manipulation": ({"rules": ["if the string prefix is \u2018ab\u2019, replace it with \u2018ca\u2019"],
                             "string": "ab" * 15}, 2),
}
CONJ_BAD = {
    "rg_countdown": [{"numbers": list(range(1, 17)), "target": 100}, {"numbers": [5, 301], "target": 400}],
    "dice": [{"dice": [36], "threshold": 2}, {"dice": [6] * 11, "threshold": 2}, {"dice": [6], "threshold": 7}],
    "rg_lcm": [{"numbers": [12]}, {"numbers": [12, 1234567]}, {"numbers": [1, 2, 3, 4, 5, 6]}],
    "string_manipulation": [{"rules": ["Make it shorter."], "string": "abc"},
                            {"rules": ["If the string prefix is 'ab', replace it with 'ca'."], "string": "abd"}],
}


def test_conjectures():
    for task, (problem, level) in CONJ_OK.items():
        statement, p = TASKS[task].conjecture(conjecture(problem))
        print(f"{task}: {statement!r} -> level {p['level']}")
        assert p["level"] == level, (task, p)
        for bad in CONJ_BAD[task]:
            assert TASKS[task].conjecture(conjecture(bad)) == (None, None), (task, bad)
        assert TASKS[task].conjecture("no blocks") == (None, None)
    _, p = TASKS["string_manipulation"].conjecture(conjecture(CONJ_OK["string_manipulation"][0]))
    assert p["rules"] == ["If the string prefix is 'ab', replace it with 'ca'."]   # canonical RG sentence
    assert problem_key({"numbers": [1, 2], "level": 1}) == problem_key({"numbers": [1, 2], "level": 9})


def test_verl_path():
    import pandas as pd
    write_parquet, compute_score = benchmark_defs("sgs/solver_simple.py", ["write_parquet", "compute_score"])
    compute_score.__globals__["TASK_BY_SOURCE"] = TASK_BY_SOURCE
    for task in FILES:
        adapter = TASKS[task]
        p = adapter.load(REPO / "data" / task / FILES[task][0])[-1]   # a level-4 val problem
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.parquet"
            write_parquet([p], path, adapter, source_prefix="val_")
            r = pd.read_parquet(path).iloc[0]
        assert r.data_source == f"val_{adapter.source}_len_4"
        gold = r.reward_model["ground_truth"]
        # Countdown's ground truth is the problem itself; its correct answer is RG's expression.
        answer = rows(task, 0)[-1]["solution"] if task == "rg_countdown" else gold
        assert compute_score(r.data_source, boxed(answer), gold) == 1.0, task
        assert compute_score(r.data_source, boxed("0"), gold) == 0.0, task


if __name__ == "__main__":
    run(globals())
