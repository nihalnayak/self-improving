"""sgs.sgs_simple (authors' SGS): selection helpers + one iteration with fake models (CPU only).

    $PYTHON tests/test_sgs_simple.py
"""

import argparse
import random

import torch
from _trace import run

from sgs.sgs_simple import conj_selection, minmax_or_one, overlong_weight, sgs_iteration
from sgs.tasks import Sorting

SOLVED, UNSOLVED, SYNTH = [5, 3, 9, 1], [7, 2, 8], [4, 1]
K = 4
N_CORRECT = {str(SOLVED): 4, str(UNSOLVED): 1, str(SYNTH): 2}   # s = 1, 0.25, 0.5


class Rollouts:
    def __init__(self, n, length=10, width=100):
        mask = torch.zeros(n, width)
        mask[:, :length] = 1
        self.batch = {"response_mask": mask, "responses": torch.zeros(n, width)}


class FakePolicy:
    """generate() answers from `reply(message_text, sample_idx)`; update() is recorded."""

    def __init__(self, reply, mini_batch_size=2):
        self.reply, self.mini_batch_size = reply, mini_batch_size
        self.updates, self.resets = [], 0

    def generate(self, messages, n, step):
        texts = [self.reply(m[0]["content"], j) for m in messages for j in range(n)]
        return Rollouts(len(texts)), texts

    def update(self, rollouts, rows, advantages, ref_log_probs=None, mask_pad=False):
        self.updates.append((list(rows), list(advantages), mask_pad))
        return {"pg_loss": 0.0}

    def reset_optimizer(self):
        self.resets += 1


def solver_reply(text, j):
    p = next(p for key, p in ((str(p), p) for p in (SOLVED, UNSOLVED, SYNTH)) if key in text)
    return f"\\boxed{{{sorted(p) if j < N_CORRECT[str(p)] else p}}}"


GUIDE_OUT = "<relevance>4</relevance>\n<redundancy>0</redundancy>\n<complexity>0</complexity>"


def run_iteration(solve_rate_max, conj_problem=SYNTH, budget=None):
    args = argparse.Namespace(task="sorting", k=K, batch_size=0, lo=0, hi=10000, too_easy_frac=0.3,
                              r_solve="percentile", solve_rate_max=solve_rate_max, solver_response_length=100,
                              conj_response_length=100, reset_optimizer=True)
    solver = FakePolicy(solver_reply)
    conj = FakePolicy(lambda text, j: f"<problem>Sort this list: {conj_problem}</problem>")
    guide = FakePolicy(lambda text, j: GUIDE_OUT)
    solved = [True, False]
    steps = []
    hook = None if budget is None else (lambda t: steps.append(t) or len(steps) >= budget)
    m, samples = sgs_iteration(1, args, [SOLVED, UNSOLVED], solved, solver, conj, guide,
                               random.Random(0), solver_step=hook)
    return m, samples, solver, conj, guide, solved


def test_overlong_weight():
    assert overlong_weight(80, 100) == 1.0
    assert abs(overlong_weight(90, 100) + 0.5) < 1e-9
    assert overlong_weight(100, 100) == -1.0
    assert overlong_weight(150, 100) == -1.0


def test_conj_selection():
    rates = [0, 0, 0.125, 0.25, 0.25, 0.5, 0.75, 1, 1, 1]
    # rates in (0, 1): [.125, .25, .25, .5, .75] -> cut = index int(0.7 * 5) = 3 -> 0.5
    assert conj_selection(rates, 0.3) == [False, False, True, True, True, True, False, False, False, False]
    assert conj_selection([0.25, 0.25, 0.25], 0.3) == [True] * 3   # ties at the cut kept
    assert conj_selection([0, 1, 1], 0.3) == [False] * 3            # none in (0, 1)
    assert conj_selection([], 0.3) == []


def test_minmax_or_one():
    assert minmax_or_one([2.0, 4.0, 3.0]).tolist() == [0.0, 1.0, 0.5]
    assert minmax_or_one([3.0, 3.0]).tolist() == [1.0, 1.0]


def test_reinforce_half():
    m, samples, solver, conj, guide, solved = run_iteration(0.5)
    rows = sorted(r for rs, _, _ in solver.updates for r in rs)
    # problems: 0 SOLVED (s=1), 1 UNSOLVED (s=.25), 2 SYNTH (s=.5); first N_CORRECT samples correct
    assert rows == [1 * K, 2 * K, 2 * K + 1], rows
    assert [len(rs) for rs, _, _ in solver.updates] == [2, 1]          # partial batch kept
    assert all(a == 1.0 for _, adv, _ in solver.updates for a in adv)
    assert all(mp for _, _, mp in solver.updates) and solver.resets == 1
    assert m["solver/n_opt_steps"] == 2 and solved == [True, True]
    (c,) = samples["conjectures"]
    assert c["problem"] == SYNTH and c["r_guide"] == 7.0 and c["r_synth"] == 1.0
    assert conj.updates == [([0], [1.0], True)] and conj.resets == 1


def test_reinforce():
    m, *_ = run_iteration(1.0)
    assert m["solver/n_train_rollouts"] == 4 + 1 + 2 and m["solver/n_opt_steps"] == 4


def test_step_budget():
    m, _, solver, conj, _, _ = run_iteration(1.0, budget=1)
    assert len(solver.updates) == 1 and m["solver/n_opt_steps"] == 1
    assert len(conj.updates) == 1   # the Conjecturer still updates


def test_duplicate_conjecture_dropped():
    m, samples, _, conj, guide, _ = run_iteration(0.5, conj_problem=SOLVED)
    assert samples["conjectures"][0]["problem"] is None
    assert m["conj/parse_rate"] == 0.0 and conj.updates == [] and guide.updates == []


if __name__ == "__main__":
    run(globals())
