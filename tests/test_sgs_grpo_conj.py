"""sgs.sgs_grpo Conjecturer step matches sgs_simple: dedup, kept-only Guide + update (CPU only).

    $PYTHON tests/test_sgs_grpo_conj.py
"""

import argparse
import random

import numpy as np
from _trace import run
from test_sgs_simple import FakePolicy, GUIDE_OUT

from sgs.sgs_grpo import conjecture, reward_and_update_conj
from sgs.sgs_simple import minmax_or_one

TARGETS = [[5, 3, 9, 1], [7, 2, 8, 6], [6, 4, 2, 9]]
NEW = [4, 1]
# target -> conjecture: target 0 repeats itself, targets 1 and 2 both propose NEW
CONJ_OF = {str(TARGETS[0]): TARGETS[0], str(TARGETS[1]): NEW, str(TARGETS[2]): NEW}


def args(legacy=False, r_solve="percentile"):
    return argparse.Namespace(task="sorting", lo=0, hi=10000, too_easy_frac=0.3, r_solve=r_solve,
                              legacy_conj=legacy, reset_optimizer=False)


def conj_reply(text, j):
    p = next(p for key, p in CONJ_OF.items() if key in text)
    return f"<problem>Sort this list: {p}</problem>"


def test_dedup():
    conj = FakePolicy(conj_reply)
    _, conjs = conjecture(1, args(), TARGETS, [0, 1, 2], [0, 1, 2], conj, {})
    assert [c["problem"] for c in conjs] == [None, NEW, None]
    assert [c["row"] for c in conjs] == [0, 1, 2]
    _, conjs = conjecture(1, args(legacy=True), TARGETS, [0, 1, 2], [0, 1, 2], conj, {})
    assert [c["problem"] for c in conjs] == [TARGETS[0], NEW, NEW]


def guide_reply(rel):
    """Guide output with relevance `rel` (score = rel + 2 + 1), or unparsable if None."""
    return lambda text, j: "no tags" if rel is None else GUIDE_OUT.replace(
        "<relevance>4", f"<relevance>{rel}")


def make_conjs(rates):
    conjs = [{"row": r, "target": TARGETS[0], "statement": f"Sort this list: [{r}, 0]",
              "problem": [r, 0], "completion": ""} for r in range(len(rates))]
    return conjs, conjs, np.array(rates)


def test_kept_only():
    # rates in (0,1): [.25, .5, .75] -> cut = index int(.7 * 3) = 2 -> .75; s=0 and s=1 dropped
    conjs, synth, rates = make_conjs([0.0, 0.25, 0.5, 0.75, 1.0])
    replies = iter([4, None, 2])   # Guide in picked order: rows 1, 2, 3; row 2 unparsable
    guide = FakePolicy(lambda text, j: guide_reply(next(replies))(text, j))
    conj = FakePolicy(None)
    m = reward_and_update_conj(1, args(), conjs, synth, rates, None, conj, guide,
                               random.Random(0), {})
    r_guide = [7.0, 6.0, 5.0]   # row 2 -> mean of parsed (7 + 5) / 2
    assert [conjs[r]["r_guide"] for r in (1, 2, 3)] == r_guide
    want = minmax_or_one([g * (1 - s) for g, s in zip(r_guide, [0.25, 0.5, 0.75])]).tolist()
    assert conj.updates == [([1, 2, 3], want, True)], conj.updates
    assert m["conj/n_picked"] == 3 and m["conj/n_opt_steps"] == 2   # mini-batch 2


def test_all_equal_weights_one():
    conjs, synth, rates = make_conjs([0.5, 0.5])
    conj = FakePolicy(None)
    reward_and_update_conj(1, args(), conjs, synth, rates, None, conj, FakePolicy(guide_reply(4)),
                           random.Random(0), {})
    assert conj.updates == [([0, 1], [1.0, 1.0], True)]


def test_legacy_trains_all():
    conjs, synth, rates = make_conjs([0.0, 0.25, 0.5, 0.75, 1.0])
    conj = FakePolicy(None)
    reward_and_update_conj(1, args(legacy=True), conjs, synth, rates, None, conj,
                           FakePolicy(guide_reply(4)), random.Random(0), {})
    assert len(conj.updates) == 1 and len(conj.updates[0][1]) == 5


def test_nocut_learnability():
    # 9 rates in (0,1) -> percentile cut = index int(.7 * 9) = 6 -> .7: drops .8, .9 and 1.0
    rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for r_solve, rows in [("percentile", list(range(7))), ("learnability", list(range(9))),
                          ("rzero", list(range(9)))]:
        conjs, synth, s = make_conjs(rates)
        conj = FakePolicy(None)
        reward_and_update_conj(1, args(r_solve=r_solve), conjs, synth, s, None, conj,
                               FakePolicy(guide_reply(4)), random.Random(0), {})
        assert conj.updates[0][0] == rows, (r_solve, conj.updates)


if __name__ == "__main__":
    run(globals())
