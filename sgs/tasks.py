"""Task definitions for the SGS trainers: prompts, verifiers and data loading.

A problem is a plain JSON list for sorting, LCM and preorder traversal, or a
JSON dictionary for countdown and sokoban. Trainers pick a task with `--task` and go through
`TASKS[name]`, which provides:

    load(path)                   jsonl -> problems
    solver_messages(p)           Solver chat
    answer(p)                    gold answer (stored as verl ground_truth)
    check(text, gold)            bool: Solver completion matches gold
    verify(text, p)              check(text, answer(p))
    level(p)                     difficulty bucket for metrics (list length / digits / nodes)
    conj_messages(p, lo, hi)     Conjecturer chat
    conjecture(text)             (statement, problem) or (None, None) if invalid
    guide_messages(p, statement) Guide chat
    source                       verl data_source stem ("sort" / "lcm" / "lcm_wo_coprime" / "preorder")
    level_name                   (singular, plural) label of level() for plots

Sorting prompts and parsers are unchanged from before this file existed (moved from
sgs/common.py and sgs/sgs_simple.py, which re-export them).
"""

import ast
import json
import math
import re
from collections import Counter
from fractions import Fraction


def user_msg(text):
    """One-turn chat. verl applies the chat template to this, never us."""
    return [{"role": "user", "content": text}]


# =============================================================================
# Sorting
# =============================================================================

# Solver: verbatim from misc/sort_benchmark.py.
SOLVER_PROMPT = (
    "Sort the numbers in the list in ascending order.\n\n"
    "List: {list_str}\n\n"
    "Return only the sorted list on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{[1, 2, 3]}}."
)


def solver_messages(xs):
    return user_msg(SOLVER_PROMPT.format(list_str=str(xs)))


_BOXED_RE = re.compile(r"\\boxed\{(.*?)\}", re.DOTALL)
_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _nums(s):
    """All numbers in `s`: int if written without a decimal point, else float. None if none."""
    nums = _NUM_RE.findall(s)
    if not nums:
        return None
    out = []
    for n in nums:
        if "." in n:
            out.append(float(n))
        else:
            out.append(int(n))
    return out


def parse_sorted(text):
    """Solver answer: first \\boxed{...}, else last [...] (misc/sort_benchmark.py)."""
    m = _BOXED_RE.search(text)
    if m:
        return _nums(m.group(1))
    brackets = _BRACKET_RE.findall(text)
    return _nums(brackets[-1]) if brackets else None


# Conjecturer: verbatim from misc/sort_proposer.py. `example_list` is the
# unsolved target x, which is how the Conjecturer is conditioned on x.
CONJ_PROMPT = (
    "I am learning to sort lists of integers in [{lo}, {hi}] in "
    "ascending order. This is the task I ultimately want to solve. "
    "Here is one example sorting problem for reference:\n\n"
    "List: {example_list}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a shorter and easier sorting problem. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler sorting problem and its solution. "
    "The input list must NOT already be sorted and must NOT be an "
    "obvious canonical example. The solution must contain exactly "
    "the same integers, including duplicates, in ascending order.\n\n"
    "Return exactly the following two blocks, replacing the placeholder "
    "lists with actual integers:\n\n"
    "<problem>\n"
    "Sort the numbers in the list in ascending order.\n"
    "List: [a, b, c, ...]\n"
    "</problem>\n"
    "<solution>\n"
    "[sorted integers]\n"
    "</solution>\n\n"
    "Write each list on a single line using comma-separated integers. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside these two blocks."
)

# v2 Conjecturer prompt: CONJ_PROMPT asking for numbers in the example's range, a 1-4 digit mix, no digit
# patterns and no copying (sgs_calib_len's prompt without its fixed list length).
_V1_ASK = "a shorter and easier sorting problem. "
assert CONJ_PROMPT.count(_V1_ASK) == 1
CONJ_PROMPT_V2 = CONJ_PROMPT.replace(_V1_ASK, (
    "a shorter sorting problem whose numbers are similar to those in the example "
    "(same range). Make the list diverse: mix 1-digit, 2-digit, 3-digit and 4-digit "
    "numbers in it. The numbers must look random, like the example's: "
    "do not use digit patterns such as consecutive digits (123, 456, 987, 890), "
    "repeated digits (11, 22, 555), or evenly spaced sequences (10, 20, 30 or 12, 23, 34). "
    "Do not copy the example: your list must not reuse the example's numbers or any run of them. "))

# Guide: paper §E.3 (relevance 0-5, redundancy 0/1, complexity 0-4), with the
# Lean "lemma / premises / conclusion" wording mapped onto sorting problems.
GUIDE_PROMPT = (
    "You are a sorting expert. Here is a seed sorting problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler sorting problem that is supposed to be useful for "
    "solving the above problem. It can be useful in that either it is a "
    "smaller version of the seed problem that can be directly used as a "
    "stepping stone, or it is a related problem that plausibly requires "
    "similar skills to solve.\n\n"
    "<problem>\n{conjecture}\n</problem>\n\n"
    "Please rate the relevance of the problem to the seed problem on a scale "
    "of 0 to 5, where 0 is \"not at all related\" and 5 is \"very useful for "
    "solving the seed problem.\" If the problem is trivial, you should give "
    "it a low score.\n\n"
    "Here is a rubric for how to score the problem:\n"
    "- 0: The problem is not at all related to the seed problem and is "
    "trivial to solve (e.g. the list has two or fewer numbers or is already "
    "sorted). OR the problem is identical to the seed problem (the same "
    "numbers, possibly reordered).\n"
    "- 1: The problem is not at all related to the seed problem (e.g. it is "
    "not a problem of sorting a list of integers in ascending order).\n"
    "- 2: The problem is related to the seed problem in that it is a sorting "
    "problem, but it is not directly useful for solving the seed problem "
    "(e.g. it is not simpler than the seed problem, or its numbers look "
    "nothing like the seed's).\n"
    "- 3: The problem is related to the seed problem and may be useful for "
    "solving the seed problem.\n"
    "- 4: The problem is directly useful for solving the seed problem. That "
    "is, if the problem was solved, the seed problem would be easier to solve "
    "(e.g. a shorter list whose numbers have similar size, duplicates and "
    "ordering patterns).\n"
    "- 5: The problem is very useful for solving the seed problem, and "
    "solving it will dramatically reduce the difficulty of the seed "
    "problem.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant parts. That is, instructions, constraints or "
    "text that are not needed to state the sorting task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4:\n"
    "- 0: The problem is minimally complex. A single instruction to sort a "
    "single list that is maximally clear.\n"
    "- 1: The problem has low complexity. Multiple related parts, but they "
    "form a cohesive sorting task.\n"
    "- 2: The problem has moderate complexity. Contains a few extra "
    "conditions or alternatives that are all on-theme.\n"
    "- 3: The problem has high complexity. Contains multiple unrelated tasks "
    "or conditions, or nested instructions that obscure the main sorting "
    "task.\n"
    "- 4: The problem has very high complexity. Many largely unrelated tasks "
    "or deeply nested instructions that are hard to parse.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)

# How a target is shown to the Guide (same statement format the Conjecturer emits).
SEED_STATEMENT = "Sort the numbers in the list in ascending order.\nList: {list_str}"


def conj_messages(target, lo, hi):
    return user_msg(CONJ_PROMPT.format(lo=lo, hi=hi, example_list=str(target)))


def guide_messages(target, conj_statement):
    seed = SEED_STATEMENT.format(list_str=str(target))
    return user_msg(GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


_PROBLEM_RE = re.compile(r"<problem>(.*?)</problem>", re.DOTALL | re.IGNORECASE)
def parse_conjecture(text):
    """(statement, list) from the last non-empty <problem> block (misc/sort_proposer.py).

    Returns (None, None) if there is no block or no bracketed list inside it.
    """
    blocks = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
    if not blocks:
        return None, None
    brackets = _BRACKET_RE.findall(blocks[-1])
    xs = _nums(brackets[-1]) if brackets else None
    return (blocks[-1], xs) if xs else (None, None)


class Sorting:
    source = "sort"
    level_name = ("Length", "Lengths")   # (singular, plural) for plot labels

    @staticmethod
    def load(path):
        """Target lists from a jsonl with a `list` field per row."""
        from datasets import load_dataset
        return [list(row["list"]) for row in load_dataset("json", data_files=path, split="train")]

    solver_messages = staticmethod(solver_messages)
    answer = staticmethod(sorted)
    parse = staticmethod(parse_sorted)

    @staticmethod
    def check(text, gold):
        return parse_sorted(text) == [int(x) for x in gold]

    @staticmethod
    def verify(text, p):
        return parse_sorted(text) == sorted(p)

    level = staticmethod(len)
    conj_messages = staticmethod(conj_messages)

    @staticmethod
    def conjecture(text):
        statement, xs = parse_conjecture(text)
        return (statement, xs) if xs is not None and len(xs) >= 2 else (statement, None)

    guide_messages = staticmethod(guide_messages)


class SortingConjV2(Sorting):
    """Sorting with the v2 Conjecturer prompt (CONJ_PROMPT_V2); Solver, verifier and Guide unchanged."""
    source = "sort_conj_v2"   # distinct so TASK_BY_SOURCE["sort"] stays Sorting

    @staticmethod
    def conj_messages(target, lo, hi):
        return user_msg(CONJ_PROMPT_V2.format(lo=lo, hi=hi, example_list=str(target)))


class SortingHint(Sorting):
    """Sorting with an optional per-row `hint` appended (misc/make_hinted_sort_data.py).

    A problem is (list, hint); rows without a hint (e.g. the val set) get the plain
    Sorting prompt. The hinted prompt is misc/sort_hint_calibrate.solver_text.
    Solver-only (sgs/solver_simple.py).
    """
    source = "sort_hint"   # distinct so TASK_BY_SOURCE["sort"] stays Sorting

    @staticmethod
    def load(path):
        from datasets import load_dataset
        return [(list(row["list"]), row.get("hint") or "")
                for row in load_dataset("json", data_files=path, split="train")]

    @staticmethod
    def solver_messages(p):
        xs, hint = p
        text = SOLVER_PROMPT.format(list_str=str(xs))
        return user_msg(text + f"\n\nHint: {hint}" if hint else text)

    @staticmethod
    def answer(p):
        return sorted(p[0])

    @staticmethod
    def level(p):
        return len(p[0])


# =============================================================================
# Least common multiple
# =============================================================================

# Solver prompt + parser: verbatim from misc/lcm_benchmark.py (copied, not
# imported: that module imports vllm/torch at the top).
LCM_SOLVER_PROMPT = (
    "Compute the least common multiple (LCM) of the following two integers.\n\n"
    "number1: {number1}\n"
    "number2: {number2}\n\n"
    "Return only the LCM on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{1234}}."
)

_MULT_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_STANDALONE_INTEGER_RE = re.compile(r"(?<![\w.+-])[0-9]+(?!\w|\.[0-9])")
_INTEGER_RE = re.compile(r"[0-9]+")
_THOUSANDS_RE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+")


def parse_product(text):
    """Parse the integer answer (LCM) from the model output.

    Prefer the first \\boxed{...}; fall back to the last complete integer.
    Returns None if nothing parses to an integer. Unlike misc/lcm_benchmark.py,
    well-formed thousands separators are accepted (\\boxed{5,312,856} -> 5312856); other commas
    (\\boxed{1,2}, \\boxed{5,31,2856}) still fail.
    """

    # Only consider text after the thinking trace
    text = text.rsplit("</think>", 1)[-1].strip()

    # Get the first boxed answer
    m = _MULT_BOXED_RE.search(text)
    if m:
        inside = m.group(1).strip()
    else:
        integers = _STANDALONE_INTEGER_RE.findall(text)
        if not integers:
            return None
        inside = integers[-1]

    if _THOUSANDS_RE.fullmatch(inside):
        inside = inside.replace(",", "")
    if not _INTEGER_RE.fullmatch(inside):
        return None
    try:
        return int(inside)
    except ValueError:
        return None


# Conjecturer: sorting's CONJ_PROMPT with the domain mapped onto LCM.
LCM_CONJ_PROMPT = (
    "I am learning to compute the least common multiple (LCM) of two positive "
    "integers that have the same number of digits. This is the task I "
    "ultimately want to solve. Here is one example LCM problem for reference:\n\n"
    "number1: {number1}\n"
    "number2: {number2}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier LCM problem. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler LCM problem and its solution. "
    "Each integer must have at least two digits and must NOT be an "
    "obvious canonical example (such as a power of 10, a number made of "
    "one repeated digit, or one integer that divides the other). The "
    "solution must be the exact least common multiple of the two integers.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with actual integers:\n\n"
    "<problem>\n"
    "Compute the least common multiple (LCM) of the following two integers.\n"
    "number1: a\n"
    "number2: b\n"
    "</problem>\n"
    "<solution>\n"
    "lcm\n"
    "</solution>\n\n"
    "Write each integer using digits only, with no commas, spaces or other "
    "separators. Do not include reasoning, explanations, Markdown fences, "
    "LaTeX, or any text outside these two blocks."
)

# Guide: sorting's GUIDE_PROMPT (paper §E.3) with the domain mapped onto LCM.
LCM_GUIDE_PROMPT = (
    "You are an LCM expert. Here is a seed least common multiple (LCM) problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler LCM problem that is supposed to be useful for "
    "solving the above problem. It can be useful in that either it is a "
    "smaller version of the seed problem that can be directly used as a "
    "stepping stone, or it is a related problem that plausibly requires "
    "similar skills to solve.\n\n"
    "<problem>\n{conjecture}\n</problem>\n\n"
    "Please rate the relevance of the problem to the seed problem on a scale "
    "of 0 to 5, where 0 is \"not at all related\" and 5 is \"very useful for "
    "solving the seed problem.\" If the problem is trivial, you should give "
    "it a low score.\n\n"
    "Here is a rubric for how to score the problem:\n"
    "- 0: The problem is not at all related to the seed problem and is "
    "trivial to solve (e.g. an integer has one digit, is 0, 1 or a power "
    "of 10, or one integer divides the other). OR the problem is identical to "
    "the seed problem (the same two integers, possibly swapped).\n"
    "- 1: The problem is not at all related to the seed problem (e.g. it is "
    "not a problem of computing the LCM of two integers).\n"
    "- 2: The problem is related to the seed problem in that it is an "
    "LCM problem, but it is not directly useful for solving the "
    "seed problem (e.g. it is not simpler than the seed problem, or its "
    "integers look nothing like the seed's).\n"
    "- 3: The problem is related to the seed problem and may be useful for "
    "solving the seed problem.\n"
    "- 4: The problem is directly useful for solving the seed problem. That "
    "is, if the problem was solved, the seed problem would be easier to solve "
    "(e.g. integers with fewer digits but a similar common-factor "
    "structure).\n"
    "- 5: The problem is very useful for solving the seed problem, and "
    "solving it will dramatically reduce the difficulty of the seed "
    "problem.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant parts. That is, instructions, constraints or "
    "text that are not needed to state the LCM task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4:\n"
    "- 0: The problem is minimally complex. A single instruction to compute "
    "the LCM of two integers that is maximally clear.\n"
    "- 1: The problem has low complexity. Multiple related parts, but they "
    "form a cohesive LCM task.\n"
    "- 2: The problem has moderate complexity. Contains a few extra "
    "conditions or alternatives that are all on-theme.\n"
    "- 3: The problem has high complexity. Contains multiple unrelated tasks "
    "or conditions, or nested instructions that obscure the main "
    "LCM task.\n"
    "- 4: The problem has very high complexity. Many largely unrelated tasks "
    "or deeply nested instructions that are hard to parse.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)

LCM_SEED_STATEMENT = ("Compute the least common multiple (LCM) of the following two integers.\n"
                      "number1: {number1}\nnumber2: {number2}")


# Operands without leading zeros; a leading "0" fails the match -> invalid.
_OPERAND_RE = {key: re.compile(rf"{key}\s*:\s*([1-9][0-9]*)\b", re.IGNORECASE)
               for key in ("number1", "number2")}


class LCM:
    """[number1, number2] per problem. Its loader must keep operands of any size exact
    (see load)."""
    source = "lcm"
    level_name = ("Digits", "Digits")

    @staticmethod
    def load(path):
        """[number1, number2] per row, read with the json module, NOT load_dataset:
        pyarrow parses integers above 2**63 (and casts any column with one) as float64,
        which rounds 16- and 32-digit operands (e.g. ...27155284046640608 ->
        ...25849943428956160). The `lcm` column must match the recomputed LCM."""
        problems = []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                a, b = row["number1"], row["number2"]
                assert type(a) is int and type(b) is int, f"non-integer operands in {path}: {row}"
                assert row.get("lcm", math.lcm(a, b)) == math.lcm(a, b), f"bad lcm in {path}: {row}"
                problems.append([a, b])
        return problems

    @staticmethod
    def solver_messages(p):
        return user_msg(LCM_SOLVER_PROMPT.format(number1=p[0], number2=p[1]))

    @staticmethod
    def answer(p):
        # str: LCMs of large operands overflow int64 in the verl parquet.
        return str(math.lcm(p[0], p[1]))

    parse = staticmethod(parse_product)

    @staticmethod
    def check(text, gold):
        return parse_product(text) == int(gold)

    @staticmethod
    def verify(text, p):
        return parse_product(text) == math.lcm(p[0], p[1])

    @staticmethod
    def level(p):
        return len(str(p[0]))

    @staticmethod
    def conj_messages(p, lo, hi):
        """`lo`/`hi` are sorting's integer range; unused here."""
        return user_msg(LCM_CONJ_PROMPT.format(number1=p[0], number2=p[1]))

    @staticmethod
    def conjecture(text):
        """(statement, [a, b]) from the last non-empty <problem> block. The problem is
        None unless both operands parse and have at least two digits."""
        blocks = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
        if not blocks:
            return None, None
        ms = [_OPERAND_RE[key].search(blocks[-1]) for key in ("number1", "number2")]
        if not all(ms):
            return None, None
        p = [int(m.group(1)) for m in ms]
        return blocks[-1], (p if min(p) >= 10 else None)

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = LCM_SEED_STATEMENT.format(number1=p[0], number2=p[1])
        return user_msg(LCM_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


class LCMWoCoprime(LCM):
    """LCM restricted to pairs with GCD > 1 (data/lcm_wo_coprime/). Everything is inherited
    from LCM: prompts, exact json loader, verifier, level, conjecture and Guide."""
    source = "lcm_wo_coprime"


# =============================================================================
# Preorder traversal
# =============================================================================

# Solver prompt + parser: verbatim from misc/preorder_benchmark.py (copied, not
# imported: that module imports vllm/torch at the top).
PREORDER_SOLVER_PROMPT = (
    "A binary tree has unique node labels. Given its inorder and postorder "
    "traversals, compute its preorder traversal.\n\n"
    "Inorder: {inorder}\n"
    "Postorder: {postorder}\n\n"
    "Return only the preorder traversal on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{[2, 0, 1]}}."
)


def parse_preorder(text):
    """Parse the first \\boxed{[...]} after the thinking trace into a list of ints, else None."""
    text = text.rsplit("</think>", 1)[-1]
    m = _MULT_BOXED_RE.search(text)
    if not m:
        return None
    inside = m.group(1).strip().strip("[]").strip()
    if not inside:
        return []
    try:
        return [int(x) for x in inside.split(",")]
    except ValueError:
        return None


def preorder_from(inorder, postorder):
    """Preorder of the binary tree with these traversals, or None if no such tree
    exists (repeated labels, different label sets or lengths, impossible split)."""
    if len(inorder) != len(postorder) or len(set(inorder)) != len(inorder) \
            or set(inorder) != set(postorder):
        return None
    pos = {x: i for i, x in enumerate(inorder)}
    out = []

    def build(in_lo, post_lo, n):
        # subtree = inorder[in_lo:in_lo+n] = postorder[post_lo:post_lo+n] as label sets
        if n == 0:
            return True
        root = postorder[post_lo + n - 1]
        i = pos[root]
        if not in_lo <= i < in_lo + n:
            return False
        out.append(root)
        n_left = i - in_lo
        return (build(in_lo, post_lo, n_left)
                and build(i + 1, post_lo + n_left, n - n_left - 1))

    return out if build(0, 0, len(inorder)) else None


# Conjecturer: sorting's CONJ_PROMPT with the domain mapped onto preorder traversal.
PREORDER_CONJ_PROMPT = (
    "I am learning to compute the preorder traversal of a binary tree with "
    "unique node labels from its inorder and postorder traversals. This is "
    "the task I ultimately want to solve. Here is one example problem for "
    "reference:\n\n"
    "Inorder: {inorder}\n"
    "Postorder: {postorder}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier preorder traversal problem. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler problem and its solution. "
    "The tree must have at least three nodes, its labels must be distinct "
    "non-negative integers, and it must NOT be an obvious canonical example "
    "(such as a tree where every node has only a left child or only a right "
    "child). The inorder and postorder traversals must both come from the "
    "same binary tree, and the solution must be that tree's preorder "
    "traversal.\n\n"
    "Return exactly the following two blocks, replacing the placeholder "
    "lists with actual integers:\n\n"
    "<problem>\n"
    "A binary tree has unique node labels. Given its inorder and postorder "
    "traversals, compute its preorder traversal.\n"
    "Inorder: [a, b, c, ...]\n"
    "Postorder: [a, b, c, ...]\n"
    "</problem>\n"
    "<solution>\n"
    "[preorder traversal]\n"
    "</solution>\n\n"
    "Write each list on a single line using comma-separated integers. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside these two blocks."
)

# Guide: sorting's GUIDE_PROMPT (paper §E.3) with the domain mapped onto preorder traversal.
PREORDER_GUIDE_PROMPT = (
    "You are a binary tree expert. Here is a seed tree traversal problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler tree traversal problem that is supposed to be useful for "
    "solving the above problem. It can be useful in that either it is a "
    "smaller version of the seed problem that can be directly used as a "
    "stepping stone, or it is a related problem that plausibly requires "
    "similar skills to solve.\n\n"
    "<problem>\n{conjecture}\n</problem>\n\n"
    "Please rate the relevance of the problem to the seed problem on a scale "
    "of 0 to 5, where 0 is \"not at all related\" and 5 is \"very useful for "
    "solving the seed problem.\" If the problem is trivial, you should give "
    "it a low score.\n\n"
    "Here is a rubric for how to score the problem:\n"
    "- 0: The problem is not at all related to the seed problem and is "
    "trivial to solve (e.g. the tree has two or fewer nodes, or every node "
    "has only a left child or only a right child). OR the problem is identical "
    "to the seed problem (the same traversals).\n"
    "- 1: The problem is not at all related to the seed problem (e.g. it is "
    "not a problem of computing a preorder traversal from inorder and "
    "postorder traversals).\n"
    "- 2: The problem is related to the seed problem in that it is a tree "
    "traversal problem, but it is not directly useful for solving the seed "
    "problem (e.g. it is not simpler than the seed problem, or its tree "
    "looks nothing like the seed's).\n"
    "- 3: The problem is related to the seed problem and may be useful for "
    "solving the seed problem.\n"
    "- 4: The problem is directly useful for solving the seed problem. That "
    "is, if the problem was solved, the seed problem would be easier to solve "
    "(e.g. a tree with fewer nodes but a similar shape and branching).\n"
    "- 5: The problem is very useful for solving the seed problem, and "
    "solving it will dramatically reduce the difficulty of the seed "
    "problem.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant parts. That is, instructions, constraints or "
    "text that are not needed to state the traversal task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4:\n"
    "- 0: The problem is minimally complex. A single instruction to compute "
    "one preorder traversal from two given traversals that is maximally clear.\n"
    "- 1: The problem has low complexity. Multiple related parts, but they "
    "form a cohesive traversal task.\n"
    "- 2: The problem has moderate complexity. Contains a few extra "
    "conditions or alternatives that are all on-theme.\n"
    "- 3: The problem has high complexity. Contains multiple unrelated tasks "
    "or conditions, or nested instructions that obscure the main "
    "traversal task.\n"
    "- 4: The problem has very high complexity. Many largely unrelated tasks "
    "or deeply nested instructions that are hard to parse.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)

PREORDER_SEED_STATEMENT = (
    "A binary tree has unique node labels. Given its inorder and postorder "
    "traversals, compute its preorder traversal.\n"
    "Inorder: {inorder}\nPostorder: {postorder}"
)

_TRAVERSAL_RE = {key: re.compile(rf"{key}\s*:\s*\[([^\[\]]*)\]", re.IGNORECASE)
                 for key in ("inorder", "postorder")}


def _int_list(s):
    try:
        return [int(x) for x in s.split(",")] if s.strip() else []
    except ValueError:
        return None


class Preorder:
    source = "preorder"
    level_name = ("Nodes", "Nodes")

    @staticmethod
    def load(path):
        """[inorder, postorder] per row. The jsonl `preorder` column is ignored
        (recomputed by answer)."""
        from datasets import load_dataset
        ds = load_dataset("json", data_files=path, split="train")
        return [[list(i), list(p)] for i, p in zip(ds["inorder"], ds["postorder"])]

    @staticmethod
    def solver_messages(p):
        return user_msg(PREORDER_SOLVER_PROMPT.format(inorder=p[0], postorder=p[1]))

    @staticmethod
    def answer(p):
        return preorder_from(p[0], p[1])

    parse = staticmethod(parse_preorder)

    @staticmethod
    def check(text, gold):
        return parse_preorder(text) == [int(x) for x in gold]

    @staticmethod
    def verify(text, p):
        return parse_preorder(text) == preorder_from(p[0], p[1])

    @staticmethod
    def level(p):
        return len(p[0])

    @staticmethod
    def conj_messages(p, lo, hi):
        """`lo`/`hi` are sorting's integer range; unused here."""
        return user_msg(PREORDER_CONJ_PROMPT.format(inorder=p[0], postorder=p[1]))

    @staticmethod
    def conjecture(text):
        """(statement, [inorder, postorder]) from the last non-empty <problem> block.
        The problem is None unless both lists parse, the tree has at least two
        nodes and the two traversals come from one binary tree."""
        blocks = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
        if not blocks:
            return None, None
        ms = [_TRAVERSAL_RE[key].search(blocks[-1]) for key in ("inorder", "postorder")]
        if not all(ms):
            return None, None
        inorder, postorder = (_int_list(m.group(1)) for m in ms)
        if inorder is None or postorder is None:
            return None, None
        ok = len(inorder) >= 2 and preorder_from(inorder, postorder) is not None
        return blocks[-1], ([inorder, postorder] if ok else None)

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = PREORDER_SEED_STATEMENT.format(inorder=p[0], postorder=p[1])
        return user_msg(PREORDER_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))

# =============================================================================
# Countdown
# =============================================================================

COUNTDOWN_SOLVER_PROMPT = (
    "Given the following numbers, construct an arithmetic expression "
    "that equals the target.\n\n"
    "Numbers: {numbers}\n"
    "Target: {target}\n\n"
    "Use every number exactly once, including duplicates. "
    "You may use only addition (+), subtraction (-), multiplication (*), "
    "division (/), and parentheses. Do not introduce other numbers.\n\n"
    "Return only the expression on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{(2 + 3) * 4}}."
)

def parse_countdown(text):
    """First boxed expression after the thinking trace, or None."""
    m = _MULT_BOXED_RE.search(text.rsplit("</think>", 1)[-1])
    return (m.group(1).strip() or None) if m else None

# Conjecturer: sorting's CONJ_PROMPT with the domain mapped onto Countdown.
COUNTDOWN_CONJ_PROMPT = (
    "I am learning to solve Countdown problems by using supplied positive "
    "integers and arithmetic operations to reach a positive integer target. "
    "This is the task I ultimately want to solve. Here is one example "
    "Countdown problem for reference:\n\n"
    "Numbers: {numbers}\n"
    "Target: {target}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier Countdown problem. Learning to solve this simpler "
    "task will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler Countdown problem and its solution. Use "
    "2-50 positive integer numbers, each at "
    "most 100, and a positive integer target at most 10000. The solution "
    "must be an expression that equals the target exactly, using every "
    "integer exactly once, including duplicates, with only addition (+), "
    "subtraction (-), multiplication (*), division (/) and parentheses. "
    "Do not introduce other integers.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with actual integers and an expression:\n\n"
    "<problem>\n"
    "numbers: a, b, ...\n"
    "target: t\n"
    "</problem>\n"
    "<solution>\narithmetic_expression\n</solution>\n\n"
    "Write each integer using digits only. Write the numbers as a "
    "comma-separated list after \"numbers:\"; do not use commas, spaces or "
    "other separators within an integer. Write the expression on a single "
    "line. Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside these two blocks."
)

# Guide: sorting's GUIDE_PROMPT with the domain mapped onto Countdown.
COUNTDOWN_GUIDE_PROMPT = (
    "You are a Countdown expert. Here is a seed Countdown problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler Countdown problem that is supposed to be useful for "
    "solving the above problem. It can be useful in that either it is a "
    "smaller version of the seed problem that can be directly used as a "
    "stepping stone, or it is a related problem that plausibly requires "
    "similar skills to solve.\n\n"
    "<problem>\n{conjecture}\n</problem>\n\n"
    "Please rate the relevance of the problem to the seed problem on a scale "
    "of 0 to 5, where 0 is \"not at all related\" and 5 is \"very useful for "
    "solving the seed problem.\" If the problem is trivial, you should give "
    "it a low score.\n\n"
    "Here is a rubric for how to score the problem:\n"
    "- 0: The problem is not at all related to the seed problem and is "
    "trivial to solve (e.g. it only asks for an obvious sum of two small "
    "numbers). OR the problem is identical to the seed (the same numbers "
    "and target, possibly with the numbers reordered).\n"
    "- 1: The problem is not a Countdown task of using every supplied number "
    "exactly once with +, -, *, / and parentheses to reach a target.\n"
    "- 2: The problem is related to the seed problem in that it is a "
    "Countdown task, but it is not directly useful for solving the seed "
    "problem (e.g. it is not simpler than the seed problem, or its numbers "
    "look nothing like the seed's).\n"
    "- 3: The problem is related to the seed problem and may be useful for "
    "solving the seed problem.\n"
    "- 4: The problem is directly useful for solving the seed problem. That "
    "is, if the problem was solved, the seed problem would be easier to solve "
    "(e.g. fewer numbers with similar sizes or a useful arithmetic pattern).\n"
    "- 5: The problem is very useful for solving the seed problem, and "
    "solving it will dramatically reduce the difficulty of the seed "
    "problem.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant parts. That is, instructions, constraints or "
    "text that are not needed to state the Countdown task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4:\n"
    "- 0: The problem is minimally complex. A single instruction to use the "
    "supplied numbers to reach the target that is maximally clear.\n"
    "- 1: The problem has low complexity. Multiple related parts, but they "
    "form a cohesive Countdown task.\n"
    "- 2: The problem has moderate complexity. Contains a few extra "
    "conditions or alternatives that are all on-theme.\n"
    "- 3: The problem has high complexity. Contains multiple unrelated tasks "
    "or conditions, or nested instructions that obscure the main "
    "Countdown task.\n"
    "- 4: The problem has very high complexity. Many largely unrelated tasks "
    "or deeply nested instructions that are hard to parse.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)

COUNTDOWN_SEED_STATEMENT = (
    "Use every supplied number exactly once to reach the target.\n"
    "numbers: {numbers}\ntarget: {target}"
)

_COUNTDOWN_MAX_NUMBERS = 50

def _countdown_inputs(p):
    numbers, target = p["numbers"], p["target"]
    if not isinstance(numbers, list) or not 2 <= len(numbers) <= _COUNTDOWN_MAX_NUMBERS \
            or any(type(n) is not int or not 1 <= n <= 100 for n in numbers) \
            or type(target) is not int or not 1 <= target <= 10000:
        raise ValueError("Countdown requires positive integer numbers and target that is within range")
    return numbers, target


def _countdown_correct(expression, p):
    """Evaluate only integer literals and arithmetic; never execute model text."""
    if not expression or len(expression) > 4096 or not re.fullmatch(r"[0-9\s()+*/-]+", expression):
        return False
    used = []

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("Unsupported arithmetic expression")

    try:
        numbers, target = _countdown_inputs(p)
        value = evaluate(ast.parse(expression, mode="eval").body)
        return Counter(used) == Counter(numbers) and value == target
    except (SyntaxError, ValueError, TypeError, KeyError, ZeroDivisionError, RecursionError):
        return False


class Countdown:
    """JSONL rows: {"numbers": [2, 3, 4], "target": 20, "level": 3}."""
    source = "countdown"
    level_name = ("Level", "Levels")

    @staticmethod
    def load(path):
        """Read and validate Countdown JSONL rows; level is the number of inputs."""
        problems = []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                numbers, target = _countdown_inputs(row)
                level = row["level"]
                if type(level) is not int or level != len(numbers):
                    raise ValueError("Countdown level must equal the number of inputs (2..50)")
                problems.append({"numbers": numbers, "target": target, "level": len(numbers)})
        return problems

    @staticmethod
    def solver_messages(p):
        return user_msg(COUNTDOWN_SOLVER_PROMPT.format(numbers=p["numbers"], target=p["target"]))

    @staticmethod
    def answer(p):
        # Keep the checking context exact through verl's Parquet round trip.
        return json.dumps({"numbers": p["numbers"], "target": p["target"]})

    parse = staticmethod(parse_countdown)

    @staticmethod
    def check(text, gold):
        return _countdown_correct(parse_countdown(text), json.loads(gold))

    @staticmethod
    def verify(text, p):
        return _countdown_correct(parse_countdown(text), p)

    @staticmethod
    def level(p):
        return p["level"]

    @staticmethod
    def conj_messages(p, lo, hi):
        """lo/hi are sorting-specific and unused."""
        return user_msg(COUNTDOWN_CONJ_PROMPT.format(numbers=p["numbers"], target=p["target"]))

    @staticmethod
    def conjecture(text):
        """Parse the last nonempty labeled problem block; ignore its solution."""
        problems = [p.strip() for p in _PROBLEM_RE.findall(text) if p.strip()]
        if not problems:
            return None, None
        block = problems[-1]
        numbers_match = re.search(r"(?im)^numbers:\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*$", block)
        target_match = re.search(r"(?im)^target:\s*([0-9]+)\s*$", block)
        if not numbers_match or not target_match:
            return None, None
        try:
            numbers = [int(n.strip()) for n in numbers_match.group(1).split(",")]
            target = int(target_match.group(1))
            numbers, target = _countdown_inputs({"numbers": numbers, "target": target})
        except (ValueError, TypeError, KeyError):
            return None, None
        p = {"numbers": numbers, "target": target, "level": len(numbers)}
        return block, p

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = COUNTDOWN_SEED_STATEMENT.format(numbers=p["numbers"], target=p["target"])
        return user_msg(COUNTDOWN_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


# =============================================================================
# Sokoban
# =============================================================================

SOKOBAN_SOLVER_PROMPT = (
    "Solve the following Sokoban puzzle by pushing all boxes onto goals.\n\n"
    "+ is a wall, - is empty, * is the player, % is the player on a goal, "
    "@ is a box, X is a goal, and $ is a box on a goal. "
    "You can push one box at a time but cannot pull boxes.\n\n"
    "Board:\n{board}\n\n"
    "Use U (up), D (down), L (left), R (right). "
    "Return only the move sequence on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{LDURRUDL}}."
)

SOKOBAN_CONJ_PROMPT = (
    "I am learning to solve Sokoban puzzles by pushing all boxes onto goals. "
    "This is the task I ultimately want to solve. Here is one example "
    "Sokoban problem for reference:\n\n"
    "Board:\n{board}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller or easier Sokoban puzzle. Learning to solve this simpler task "
    "will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler Sokoban problem and its solution. "
    "Create a new board rather than copying the target or using an obvious "
    "canonical example. Explore varied board dimensions, wall layouts, "
    "box and goal placements, and player starting positions. Choose a "
    "layout that practices a useful skill from the target, such as navigating "
    "around boxes, planning pushes or avoiding deadlocks.\n\n"
    "Use + wall, - empty, * player, % player on goal, @ box, X goal, "
    "$ box on goal. The board must be rectangular with 3-10 cells per side, "
    "a wall boundary, exactly one player, and 1-6 boxes with equally many "
    "goals. At least one box must be off a goal. You can push one box at a "
    "time but cannot pull boxes. The solution must put every box on a goal "
    "using at most 80 moves: U (up), D (down), L (left), R (right).\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with your actual board rows and move sequence. The placeholder rows "
    "do not prescribe a board size or layout:\n\n"
    '<problem>\n{{"board": ["row_1", "row_2", "...", "row_n"]}}\n</problem>\n'
    "<solution>\nmove_sequence\n</solution>\n\n"
    "Write the board as a JSON list of equal-length strings and the solution "
    "as a single line containing only UDLR letters. Do not include reasoning, "
    "explanations, Markdown fences or text outside these two blocks."
)

# Guide: sorting's GUIDE_PROMPT with the domain mapped onto Sokoban.
SOKOBAN_GUIDE_PROMPT = (
    "You are a Sokoban expert. Here is a seed Sokoban problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler Sokoban problem that is supposed to be useful for "
    "solving the above problem. It can be useful in that either it is a "
    "smaller version of the seed problem that can be directly used as a "
    "stepping stone, or it is a related problem that plausibly requires "
    "similar skills to solve.\n\n"
    "<problem>\n{conjecture}\n</problem>\n\n"
    "Board symbols: + wall, - empty, * player, % player on goal, @ box, "
    "X goal, $ box on goal. The objective is to push all boxes onto goals "
    "without pulling boxes.\n\n"
    "Please rate the relevance of the problem to the seed problem on a scale "
    "of 0 to 5, where 0 is \"not at all related\" and 5 is \"very useful for "
    "solving the seed problem.\" If the problem is trivial, you should give "
    "it a low score.\n\n"
    "Here is a rubric for how to score the problem:\n"
    "- 0: The problem is trivial and offers no useful practice toward the seed "
    "(e.g. an isolated box immediately beside a goal requiring only one "
    "obvious push). OR the problem is identical to the seed board.\n"
    "- 1: The problem is not a Sokoban puzzle about pushing boxes onto goals.\n"
    "- 2: The problem is a Sokoban puzzle, but it is not directly useful for "
    "the seed (e.g. it is not simpler or its layout requires unrelated skills).\n"
    "- 3: The problem is related to the seed and may help practice similar "
    "navigation or box-pushing skills.\n"
    "- 4: The problem is directly useful for solving the seed. For example, "
    "it isolates a similar corridor, pushing-order constraint or deadlock "
    "avoidance pattern on a simpler board or with fewer boxes.\n"
    "- 5: The problem is a highly useful stepping stone whose solution "
    "teaches a planning strategy that substantially simplifies the seed.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant instructions, constraints or text that are "
    "not needed to state the Sokoban task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4. Judge the clarity of the statement, not the board size, "
    "number of boxes or difficulty of solving the puzzle:\n"
    "- 0: A single Sokoban board with a clearly specified objective.\n"
    "- 1: Multiple related parts that form a cohesive Sokoban task.\n"
    "- 2: A few extra conditions or alternatives that are all on-theme.\n"
    "- 3: Multiple unrelated tasks or conditions, or nested instructions "
    "that obscure the main Sokoban task.\n"
    "- 4: Many largely unrelated tasks or deeply nested instructions "
    "that are hard to parse.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)

# (board size, boxes, solution search-depth limit), matching the benchmark anchors.
_SOKOBAN_BOUNDS = ((6, 1, 12), (7, 1, 20), (8, 2, 30), (9, 2, 45),
                   (8, 3, 45), (10, 4, 65), (10, 6, 80))


def parse_sokoban(text):
    """First boxed nonempty UDLR sequence after the thinking trace, or None."""
    m = _MULT_BOXED_RE.search(text.rsplit("</think>", 1)[-1])
    moves = m.group(1).strip() if m else ""
    return moves if re.fullmatch(r"[UDLR]+", moves) else None


def _sokoban_board(board):
    """Validate rows and normalize RG's optional spaces between board cells."""
    if not isinstance(board, list) or any(not isinstance(row, str) for row in board):
        raise ValueError("Sokoban board must be a list of row strings")
    rows = ["".join(row.split()) for row in board]
    if len(rows) < 3 or len(rows[0]) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Sokoban board must be rectangular and at least 3x3")
    cells = "".join(rows)
    boxes = cells.count("@") + cells.count("$")
    goals = cells.count("X") + cells.count("$") + cells.count("%")
    if set(cells) - set("+-*@X$%") or cells.count("*") + cells.count("%") != 1 \
            or boxes < 1 or boxes != goals or set(rows[0] + rows[-1]) != {"+"} \
            or any(row[0] != "+" or row[-1] != "+" for row in rows):
        raise ValueError("Sokoban needs walls, one player and equal positive box/goal counts")
    return rows


def _sokoban_correct(moves, board):
    if not moves:
        return False
    try:
        rows = _sokoban_board(board)
    except (ValueError, TypeError):
        return False
    walls, boxes, goals = set(), set(), set()
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            pos = (x, y)
            if cell == "+":
                walls.add(pos)
            if cell in "@$":
                boxes.add(pos)
            if cell in "X$%":
                goals.add(pos)
            if cell in "*%":
                player = pos
    directions = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
    for move in moves:
        dx, dy = directions[move]
        dest = player[0] + dx, player[1] + dy
        if dest in walls:
            continue
        if dest in boxes:
            beyond = dest[0] + dx, dest[1] + dy
            if beyond in walls or beyond in boxes:
                continue
            boxes.remove(dest)
            boxes.add(beyond)
        player = dest
    return boxes == goals


class Sokoban:
    """JSONL rows: {"board": ["+++++", "+*@X+", "+---+", "+++++"], "level": 1}."""
    source = "sokoban"
    level_name = ("Level", "Levels")

    @staticmethod
    def load(path):
        problems = []
        with open(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                level = row["level"]
                if type(level) is not int or not 1 <= level <= len(_SOKOBAN_BOUNDS):
                    raise ValueError("Sokoban level must be in 1..7")
                problems.append({"board": _sokoban_board(row["board"]), "level": level})
        return problems

    @staticmethod
    def solver_messages(p):
        return user_msg(SOKOBAN_SOLVER_PROMPT.format(board="\n".join(p["board"])))

    @staticmethod
    def answer(p):
        return json.dumps({"board": p["board"]})

    parse = staticmethod(parse_sokoban)

    @staticmethod
    def check(text, gold):
        return _sokoban_correct(parse_sokoban(text), json.loads(gold)["board"])

    @staticmethod
    def verify(text, p):
        return _sokoban_correct(parse_sokoban(text), p["board"])

    @staticmethod
    def level(p):
        return p["level"]

    @staticmethod
    def conj_messages(p, lo, hi):
        """lo/hi are sorting-specific and unused."""
        return user_msg(SOKOBAN_CONJ_PROMPT.format(board="\n".join(p["board"])))

    @staticmethod
    def conjecture(text):
        """Parse the last nonempty problem block; ignore the supplied solution."""
        problems = [p.strip() for p in _PROBLEM_RE.findall(text) if p.strip()]
        if not problems:
            return None, None
        try:
            board = _sokoban_board(json.loads(problems[-1])["board"])
            boxes = sum(row.count("@") + row.count("$") for row in board)
            level = next((i for i, (size, maximum, _) in enumerate(_SOKOBAN_BOUNDS, 1)
                          if max(len(board), len(board[0])) <= size and boxes <= maximum), None)
            if level is None or not any("@" in row for row in board):
                return None, None
            return "Board:\n" + "\n".join(board), {"board": board, "level": level}
        except (ValueError, TypeError, KeyError):
            return None, None

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = "Sokoban: push all boxes onto goals.\n" + "\n".join(p["board"])
        return user_msg(SOKOBAN_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


TASKS = {"sorting": Sorting, "sorting_conj_v2": SortingConjV2, "sorting_hint": SortingHint, "lcm": LCM,
         "lcm_wo_coprime": LCMWoCoprime, "preorder": Preorder,
         "countdown": Countdown, "sokoban": Sokoban}
TASK_BY_SOURCE = {t.source: t for t in TASKS.values()}
