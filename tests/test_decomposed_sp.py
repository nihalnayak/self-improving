"""sgs.decomposed_sp: bin split, Solver-written tasks (length check + dedup), 10-step rounds (CPU only).

    $PYTHON tests/test_decomposed_sp.py
"""

import argparse
import json
import random
import re
import tempfile

import numpy as np
import pandas as pd
from _trace import run
from test_sgs_simple import FakePolicy

from sgs import decomposed_sp
from sgs.decomposed_sp import CALIB_STATE, DSP_STATE, dsp_iteration, generate_bins, split_bins

CALIB = [[3, 1], [2, 1, 4, 3]]   # levels 2 and 4


def solver_reply(text, j):
    """Conjecture prompt -> list of the requested length with a fresh first item (no duplicates);
    Solver prompt -> correct on samples j < 2 (s = 0.25 with k = 8)."""
    m = re.search(r"exactly (\d+) integers", text)
    if m:
        solver_reply.n += 1
        return f"<problem>Sort this list: {[solver_reply.n] + [7] * (int(m.group(1)) - 1)}</problem>"
    p = json.loads(re.search(r"List: (\[[\d, ]+\])", text).group(1))
    return f"\\boxed{{{sorted(p) if j < 2 else p}}}"


solver_reply.n = 1000


def make_args(solver, out_dir, n_synth=6, mbs=2):
    return argparse.Namespace(solver=solver, task="sorting", k=8, lo=0, hi=10000, seed=0, n_synth=n_synth,
                              round_steps=10, conj_prompt="v1", calib_k=2, len_temp=1.0, out_dir=out_dir,
                              calib_dataset=None, val_dataset=None, mini_batch_size=mbs, kl_coef=0.0,
                              solve_rate_max=0.5, solver_response_length=100, reset_optimizer=False)


def test_split_bins():
    targets = [[i, 0] for i in range(10)]
    bins = split_bins(targets, [2, 4, 8], seed=0)
    assert sorted(len(b) for b in bins.values()) == [3, 3, 4]
    assert sorted(x[0] for b in bins.values() for x in b) == list(range(10))


def test_generate_dedup_and_length():
    seen = {json.dumps([1, 2])}
    replies = iter(["<problem>Sort this list: [1, 2]</problem>",      # in seen
                    "<problem>Sort this list: [5, 6, 7]</problem>",   # wrong length
                    "<problem>Sort this list: [8, 9]</problem>",      # kept
                    "<problem>Sort this list: [8, 9]</problem>"])     # duplicate within round
    model = FakePolicy(lambda text, j: next(replies, "<problem>Sort this list: [3, 4]</problem>"))
    args = make_args("grpo", None, n_synth=4)
    w = pd.Series([1.0], index=[2])
    conjs, synth = generate_bins(1, args, model, {2: [[9, 9]]}, seen, w, random.Random(0),
                                 np.random.default_rng(0), {})
    assert synth[:1] == [[8, 9]] and [8, 9] not in synth[1:] and [1, 2] not in synth
    assert [c["dup"] for c in conjs[:4]] == [True, False, False, True]
    assert [c["len_ok"] for c in conjs[:4]] == [True, False, True, True]
    assert json.dumps([8, 9]) in seen


def run_round(solver_kind, budget=None):
    CALIB_STATE.update(problems=CALIB, steps=0)   # pre-loaded: skip the jsonl
    targets = [[i, 50, 40, 30] for i in range(6)]
    DSP_STATE["bins"] = split_bins(targets, [2, 4], 0)
    DSP_STATE["seen"] = {json.dumps(p) for p in targets + CALIB}
    solver = FakePolicy(solver_reply)
    steps = []
    hook = None if budget is None else (lambda t: steps.append(t) or len(steps) >= budget)
    with tempfile.TemporaryDirectory() as d:
        m, _ = dsp_iteration(1, make_args(solver_kind, d), targets, [False] * 6, solver, None,
                             FakePolicy(None), random.Random(0), solver_step=hook)
    return m, solver


def test_grpo_round_is_10_steps():
    m, solver = run_round("grpo")
    assert m["dsp/round_steps"] == 10 and CALIB_STATE["steps"] == 10
    assert solver.resets == 0
    assert m["dsp/n_gen_batches"] == 4   # 6 tasks -> 3 chunks of 2 per batch


def test_reinforce_round_is_10_steps():
    m, solver = run_round("reinforce")
    # 6 tasks x 2 correct (s = 0.25) = 12 rows -> 6 steps of 2 per batch -> 2 batches, stop at 10
    assert m["dsp/round_steps"] == 10 and len(solver.updates) == 10
    assert solver.resets == 0 and m["dsp/n_gen_batches"] == 2


def test_budget_stops_round():
    m, _ = run_round("grpo", budget=3)
    assert m["dsp/round_steps"] == 3


if __name__ == "__main__":
    run(globals())
