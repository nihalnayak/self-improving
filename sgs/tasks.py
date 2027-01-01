"""Task definitions for the SGS trainers: prompts, verifiers and data loading.

A problem is a plain JSON list for sorting, LCM and preorder traversal, or a
JSON dictionary for countdown, sokoban and the Reasoning Gym tasks. Trainers pick a task with `--task` and go through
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

The Reasoning Gym tasks (rg_countdown, dice, rg_lcm, string_manipulation) also provide

    ladder                       calibration ladder cells (data rows carry the 1-based cell index)
    ssp_messages(p, level)       Conjecturer chat asking for a problem in ladder cell `level` (SSP)

Sorting prompts and parsers were moved from sgs/common.py and sgs/sgs_simple.py, which re-export
them; the Conjecturer prompt no longer asks for a solution.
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


def problem_key(p):
    """Identity of a problem for duplicate checks: its JSON without the `level` label, which differs
    between data files (RG level) and Conjecturer output (ladder cell) for the same problem."""
    return json.dumps({k: v for k, v in p.items() if k != "level"} if isinstance(p, dict) else p)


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


# Conjecturer: misc/sort_proposer.py's prompt without its <solution> block (only <problem> is parsed).
# `example_list` is the unsolved target x, which is how the Conjecturer is conditioned on x.
# Template for the other tasks' problem-only Conjecturer prompts (see the RG tasks below).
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
    "Generate one such simpler sorting problem. "
    "The input list must NOT already be sorted and must NOT be an "
    "obvious canonical example.\n\n"
    "Return exactly the following block, replacing the placeholder "
    "list with actual integers:\n\n"
    "<problem>\n"
    "Sort the numbers in the list in ascending order.\n"
    "List: [a, b, c, ...]\n"
    "</problem>\n\n"
    "Write the list on a single line inside the <problem> block, using comma-separated integers. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside this block."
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

COUNTDOWN_CONJ_PROMPT = (
    "I am learning to solve Countdown problems by combining supplied numbers "
    "to reach a target. This is the task I ultimately want to solve. "
    "Here is one example Countdown problem for reference:\n\n"
    "Numbers: {numbers}\nTarget: {target}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller or easier Countdown problem. Learning to solve this simpler "
    "task will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler Countdown problem and its solution. "
    "Create a new problem rather than copying the reference or using an "
    "obvious canonical example. Explore varied numbers, targets and "
    "arithmetic combinations while practicing skills useful for the "
    "reference problem.\n\n"
    "Use 2-6 positive integer numbers, each at most 300, and a positive "
    "integer target at most 5000. The solution must be an expression that "
    "equals your target exactly, using every supplied number exactly once, "
    "including duplicates, with only +, -, *, / and parentheses. "
    "Do not introduce other numbers.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with your actual numbers, target and expression. The placeholders "
    "do not prescribe particular values or a fixed number of inputs:\n\n"
    '<problem>\n{{"numbers": [a, b, ...], "target": t}}\n</problem>\n'
    "<solution>\narithmetic_expression\n</solution>\n\n"
    "Write the problem as valid JSON with integer values and the expression "
    "on a single line. Do not include reasoning, explanations, Markdown "
    "fences, LaTeX or text outside these two blocks."
)

# Upper envelopes of misc/rg_levels_benchmark.py's anchors. Synthetic labels use
# the first envelope that covers the puzzle, not a measured difficulty score.
_COUNTDOWN_BOUNDS = ((3, 20, 80), (3, 40, 150), (4, 60, 250), (4, 80, 350),
                     (5, 100, 500), (5, 120, 800), (6, 150, 1200),
                     (6, 180, 2000), (6, 220, 3500), (6, 300, 5000))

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
    "- 0: The problem is trivial and offers no useful practice toward the seed "
    "(e.g. it only asks for an obvious sum of two small numbers). OR the "
    "problem is identical to the seed (the same numbers and target, possibly "
    "with the numbers reordered).\n"
    "- 1: The problem is not a Countdown task of using every supplied number "
    "exactly once with +, -, *, / and parentheses to reach a target.\n"
    "- 2: The problem is a Countdown task, but it is not directly useful for "
    "the seed (e.g. it is not simpler or requires unrelated arithmetic).\n"
    "- 3: The problem is related to the seed and may help practice similar "
    "arithmetic operations or combinations of numbers.\n"
    "- 4: The problem is directly useful for solving the seed. For example, "
    "it uses fewer numbers while preserving a useful multiplication, "
    "division or intermediate-target pattern.\n"
    "- 5: The problem is a highly useful stepping stone whose solution "
    "teaches an arithmetic strategy that substantially simplifies the seed.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant instructions, constraints or text that are "
    "not needed to state the Countdown task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4. Judge the clarity of the statement, not the arithmetic "
    "difficulty of the puzzle:\n"
    "- 0: A single Countdown task with clearly specified numbers and target.\n"
    "- 1: Multiple related parts that form a cohesive Countdown task.\n"
    "- 2: A few extra conditions or alternatives that are all on-theme.\n"
    "- 3: Multiple unrelated tasks or conditions, or nested instructions "
    "that obscure the main Countdown task.\n"
    "- 4: Many largely unrelated tasks or deeply nested instructions "
    "that are hard to parse.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)


def parse_countdown(text):
    """First boxed expression after the thinking trace, or None."""
    m = _MULT_BOXED_RE.search(text.rsplit("</think>", 1)[-1])
    return (m.group(1).strip() or None) if m else None


def _countdown_inputs(p):
    numbers, target = p["numbers"], p["target"]
    if not isinstance(numbers, list) or len(numbers) < 2 \
            or any(type(n) is not int or n <= 0 for n in numbers) \
            or type(target) is not int or target <= 0:
        raise ValueError("Countdown requires positive integer numbers and target")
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
    """JSONL rows: {"numbers": [2, 3, 4], "target": 20, "level": 1}."""
    source = "countdown"
    level_name = ("Level", "Levels")

    @staticmethod
    def load(path):
        problems = []
        with open(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                numbers, target = _countdown_inputs(row)
                level = row["level"]
                if type(level) is not int or not 1 <= level <= len(_COUNTDOWN_BOUNDS):
                    raise ValueError("Countdown level must be in 1..10")
                problems.append({"numbers": numbers, "target": target, "level": level})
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
        """Parse the last nonempty problem block; ignore the supplied solution."""
        problems = [p.strip() for p in _PROBLEM_RE.findall(text) if p.strip()]
        if not problems:
            return None, None
        try:
            row = json.loads(problems[-1])
            numbers, target = _countdown_inputs(row)
            level = next((i for i, (n, value, maximum) in enumerate(_COUNTDOWN_BOUNDS, 1)
                          if len(numbers) <= n and max(numbers) <= value and target <= maximum), None)
            if level is None:
                return None, None
            p = {"numbers": numbers, "target": target, "level": level}
            statement = f"Numbers: {numbers}\nTarget: {target}"
            return statement, p
        except (ValueError, TypeError, KeyError):
            return None, None

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = f"Countdown: use every number exactly once.\nNumbers: {p['numbers']}\nTarget: {p['target']}"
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


# =============================================================================
# Reasoning Gym tasks on RG curriculum levels: countdown, dice, lcm, string manipulation
# =============================================================================
# Data from misc/gen_rg_data.py. Val/train rows carry the RG curriculum level (1-4 = global level 0-3,
# pinned by misc.rg_levels.rg_levels); calibration rows carry the 1-based index of the task's `ladder`
# cell. ssp_messages(x, level) asks the frozen model for a problem in ladder cell `level` (Simplified
# Self Play, sgs.sgs_calib_len*). Conjecturer prompts, ladders and target sentences are moved from
# misc/sgs_easier.py and misc/rg_easier.py, which import them from here.

_RETURN = "Return exactly the following two blocks"


def with_target(prompt, sentence):
    """Insert an explicit-difficulty sentence before the output-format paragraph."""
    assert prompt.count(_RETURN) == 1
    return prompt.replace(_RETURN, sentence + _RETURN)


def last_boxed(text):
    """Content of the last \\boxed{...} after the thinking trace, with nested braces intact."""
    text = text.rsplit("</think>", 1)[-1]
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def _ladder_level(ladder, fits):
    """1-based index of the first ladder cell that `fits`, or None."""
    return next((i for i, cell in enumerate(ladder, 1) if fits(*cell)), None)


def _int_list(xs, lo=1):
    return isinstance(xs, list) and xs and all(type(x) is int and x >= lo for x in xs)


# ---- Dice -------------------------------------------------------------------

DICE_SOLVER_PROMPT = (
    "Solve the following dice probability problem.\n\n"
    "Dice: {dice}\nThreshold: {threshold}\n\n"
    "Each entry in Dice is the number of sides of one fair die whose faces are numbered "
    "from 1 to that number. All dice are rolled at once. Find the probability that the sum "
    "of all dice is at least the threshold.\n\n"
    "Return only the probability as a reduced fraction on a single line, enclosed in \\boxed{{}}, "
    "e.g. \\boxed{{3/8}}."
)

# Countdown/Sokoban CONJ_PROMPT with the domain mapped onto dice.
DICE_CONJ_PROMPT = (
    "I am learning to solve dice probability problems: given dice rolled together, find the "
    "probability that their sum is at least a threshold. This is the task I ultimately want "
    "to solve. Here is one example dice problem for reference:\n\n"
    "Dice: {dice}\nThreshold: {threshold}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller or easier dice problem. Learning to solve this simpler "
    "task will be a stepping stone toward solving the more challenging task.\n\n"
    "Generate one such simpler dice problem and its solution. "
    "Create a new problem rather than copying the reference or using an "
    "obvious canonical example. Explore varied numbers of dice, die sizes "
    "and thresholds while practicing skills useful for the reference problem.\n\n"
    "Use 1-5 dice, each with 2-20 sides, and a positive integer threshold that "
    "some roll can reach. The solution is the probability that the sum of all "
    "dice is at least the threshold, as a reduced fraction.\n\n"
    "Return exactly the following two blocks, replacing the placeholders "
    "with your actual dice, threshold and fraction. The placeholders "
    "do not prescribe particular values or a fixed number of dice:\n\n"
    '<problem>\n{{"dice": [s1, s2, ...], "threshold": t}}\n</problem>\n'
    "<solution>\np/q\n</solution>\n\n"
    "Write the problem as valid JSON with integer values and the fraction "
    "on a single line. Do not include reasoning, explanations, Markdown "
    "fences, LaTeX or text outside these two blocks."
)
DICE_TARGET = "Use exactly {n} dice, and make the largest die have exactly {s} sides.\n\n"

# RG dice Conjecturer: sorting's problem-only CONJ_PROMPT mapped onto dice, limits at RG curriculum
# level 3 (10 dice, d35). Explicit cell: RG_DICE_ASK -> RG_DICE_TARGET, as sorting's calib v1.
RG_DICE_CONJ_PROMPT = (
    "I am learning to solve dice probability problems: given up to 10 dice, each with 2-35 sides, "
    "rolled together, find the probability that their sum is at least a threshold. "
    "This is the task I ultimately want to solve. Here is one example dice problem for reference:\n\n"
    "Dice: {dice}\nThreshold: {threshold}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier dice problem. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler dice problem. "
    "The threshold must be a positive integer that some roll can reach, and the problem must NOT "
    "be an obvious canonical example.\n\n"
    "Return exactly the following block, replacing the placeholders "
    "with actual integers:\n\n"
    '<problem>\n{{"dice": [s1, s2, ...], "threshold": t}}\n</problem>\n\n'
    "Write the JSON on a single line inside the <problem> block. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside this block."
)
RG_DICE_ASK = "a smaller and easier dice problem. "
RG_DICE_TARGET = "a smaller and easier dice problem with exactly {n} dice, the largest having exactly {s} sides. "
assert RG_DICE_CONJ_PROMPT.count(RG_DICE_ASK) == 1
# (dice, sides of the largest die): one cell per dice count; the die size of the RG curriculum
# level whose num_dice covers it (4d20 / 6d25 / 8d30 / 10d35). Last cell = train level.
DICE_LADDER = ((2, 20), (3, 20), (4, 20), (5, 25), (6, 25), (7, 30), (8, 30), (9, 35), (10, 35))

DICE_GUIDE_PROMPT = (
    "You are a probability expert. Here is a seed dice probability problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler dice probability problem that is supposed to be useful for "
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
    "- 0: The problem is identical to the seed (the same dice and threshold, possibly with the dice reordered), "
    "OR it is trivial (e.g. a single die, or a threshold every roll reaches).\n"
    "- 1: The problem is not a task of finding the probability that the sum of fair dice rolled together "
    "is at least a threshold.\n"
    "- 2: The problem is a dice-sum probability task, but it is not simpler than the seed (it has as many "
    "dice as the seed or more), or its die sizes are of a very different scale from the seed's.\n"
    "- 3: The problem has fewer dice than the seed, but it is a canonical example (e.g. all six-sided "
    "dice, or all dice identical).\n"
    "- 4: The problem has fewer dice than the seed, with a mix of die sizes and a threshold in a similar "
    "position among the possible sums as the seed's, so the counting carries over to the seed.\n"
    "- 5: As for 4, and the problem isolates one sub-step of the seed (e.g. a few of the seed's own dice "
    "with a matching threshold).\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant instructions, constraints or text that are "
    "not needed to state the dice task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4. Judge the clarity of the statement, not the number of "
    "dice or difficulty of the counting:\n"
    "- 0: A single dice task with clearly specified dice and threshold.\n"
    "- 1: Multiple related parts that form a cohesive dice task.\n"
    "- 2: A few extra conditions or alternatives that are all on-theme.\n"
    "- 3: Multiple unrelated tasks or conditions, or nested instructions "
    "that obscure the main dice task.\n"
    "- 4: Many largely unrelated tasks or deeply nested instructions "
    "that are hard to parse.\n\n"
    "First, in two or three sentences, compare the problem with the seed: how many dice each has, whether "
    "any of the seed's die sizes reappear, and how the die sizes and thresholds compare.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)


def dice_prob(dice, threshold):
    dist = Counter({0: 1})
    total = 1
    for s in dice:
        new = Counter()
        for k, v in dist.items():
            for face in range(1, s + 1):
                new[k + face] += v
        dist, total = new, total * s
    return Fraction(sum(v for k, v in dist.items() if k >= threshold), total)


def parse_fraction(s):
    m = re.fullmatch(r"\s*(\d+)\s*(?:/\s*(\d+)\s*)?", s or "")
    if not m or m.group(2) == "0":
        return None
    return Fraction(int(m.group(1)), int(m.group(2) or 1))


def to_fraction(s):
    """parse_fraction after rewriting \\frac / \\dfrac / \\tfrac{a}{b} as a/b."""
    if s is None:
        return None
    s = re.sub(r"\\[dt]?frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}", r"\1/\2", s)
    return parse_fraction(s.replace("$", ""))


def parse_dice(text):
    return to_fraction(last_boxed(text))


class Dice:
    """JSONL rows: {"dice": [20, 13, 4, 4], "threshold": 31, "level": 1}."""
    source = "dice"
    level_name = ("Level", "Levels")
    ladder = DICE_LADDER

    @staticmethod
    def load(path):
        problems = []
        with open(path) as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    assert _int_list(row["dice"]) and type(row["threshold"]) is int and row["level"] >= 1, row
                    problems.append({"dice": row["dice"], "threshold": row["threshold"], "level": row["level"]})
        return problems

    @staticmethod
    def solver_messages(p):
        return user_msg(DICE_SOLVER_PROMPT.format(dice=p["dice"], threshold=p["threshold"]))

    @staticmethod
    def answer(p):
        return str(dice_prob(p["dice"], p["threshold"]))

    parse = staticmethod(parse_dice)

    @staticmethod
    def check(text, gold):
        return parse_dice(text) == Fraction(gold)

    @staticmethod
    def verify(text, p):
        return parse_dice(text) == dice_prob(p["dice"], p["threshold"])

    @staticmethod
    def level(p):
        return p["level"]

    @staticmethod
    def conj_messages(p, lo=None, hi=None):
        """lo/hi are sorting-specific and unused."""
        return user_msg(RG_DICE_CONJ_PROMPT.format(dice=p["dice"], threshold=p["threshold"]))

    @staticmethod
    def ssp_messages(p, level):
        n, s = DICE_LADDER[level - 1]
        return user_msg(RG_DICE_CONJ_PROMPT.format(dice=p["dice"], threshold=p["threshold"]).replace(
            RG_DICE_ASK, RG_DICE_TARGET.format(n=n, s=s)))

    @staticmethod
    def conjecture(text):
        """Parse the last nonempty problem block; ignore the supplied solution."""
        problems = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
        try:
            row = json.loads(problems[-1])
            dice, t = row["dice"], row["threshold"]
        except (IndexError, ValueError, TypeError, KeyError):
            return None, None
        if not (_int_list(dice, 2) and len(dice) <= 10 and max(dice) <= 35
                and type(t) is int and 1 <= t <= sum(dice)):
            return None, None
        level = _ladder_level(DICE_LADDER, lambda n, s: len(dice) <= n and max(dice) <= s)
        return f"Dice: {dice}\nThreshold: {t}", {"dice": dice, "threshold": t, "level": level}

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = f"Dice: {p['dice']}\nThreshold: {p['threshold']}"
        return user_msg(DICE_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


# ---- Countdown on RG curriculum levels ---------------------------------------

COUNTDOWN_TARGET = ("Use exactly {n} numbers, make the largest number exactly {v}, and keep the target at "
                    "most {m}.\n\n")

# RG Countdown Conjecturer: sorting's problem-only CONJ_PROMPT mapped onto Countdown, limits at RG
# curriculum level 3. Explicit cell: RG_COUNTDOWN_ASK -> RG_COUNTDOWN_TARGET, as sorting's calib v1.
RG_COUNTDOWN_CONJ_PROMPT = (
    "I am learning to solve Countdown problems: combine up to 15 numbers, each at most 300, to reach a "
    "target of at most 10000. "
    "This is the task I ultimately want to solve. "
    "Here is one example Countdown problem for reference:\n\n"
    "Numbers: {numbers}\nTarget: {target}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier Countdown problem, with fewer numbers than the example. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler Countdown problem. "
    "The target must be reachable using every number exactly once with only +, -, *, / and "
    "parentheses, and the problem must NOT be an obvious canonical example.\n\n"
    "Return exactly the following block, replacing the placeholders "
    "with actual integers:\n\n"
    '<problem>\n{{"numbers": [a, b, ...], "target": t}}\n</problem>\n\n'
    "Write the JSON on a single line inside the <problem> block. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside this block."
)
RG_COUNTDOWN_ASK = "a smaller and easier Countdown problem, with fewer numbers than the example. "
# Matches the calibration cells (misc/gen_rg_data.ladder_config: values 1..v, target 100..m).
RG_COUNTDOWN_TARGET = ("a smaller and easier Countdown problem with exactly {n} numbers, each at most {v}, "
                       "and a target between 100 and {m}. ")
assert RG_COUNTDOWN_CONJ_PROMPT.count(RG_COUNTDOWN_ASK) == 1

# RG Countdown Guide: COUNTDOWN_GUIDE_PROMPT with a rubric of checkable features and a short comparison
# before the scores (the seed is shown in the problem's format, see RGCountdown.guide_messages).
RG_COUNTDOWN_GUIDE_PROMPT = (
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
    "- 0: The problem is identical to the seed (the same numbers and target, possibly with the numbers "
    "reordered), OR it is trivial (e.g. two numbers, or an obvious sum of small numbers).\n"
    "- 1: The problem is not a Countdown task of using every supplied number exactly once with +, -, *, "
    "/ and parentheses to reach a target.\n"
    "- 2: The problem is a Countdown task, but it is not simpler than the seed (it has as many numbers "
    "as the seed or more), or its numbers and target are of a very different size from the seed's.\n"
    "- 3: The problem has fewer numbers than the seed, but its values look unrelated to the seed's (e.g. "
    "evenly spaced or patterned numbers, or a target far from anything the numbers suggest).\n"
    "- 4: The problem has fewer numbers than the seed, with numbers and a target of similar magnitude "
    "to the seed's, so the arithmetic it practises carries over to the seed.\n"
    "- 5: As for 4, and the problem isolates one sub-step of the seed (e.g. a few of the seed's own numbers "
    "combined toward a partial target).\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant instructions, constraints or text that are "
    "not needed to state the Countdown task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4. Judge the clarity of the statement, not the arithmetic "
    "difficulty of the puzzle:\n"
    "- 0: A single Countdown task with clearly specified numbers and target.\n"
    "- 1: Multiple related parts that form a cohesive Countdown task.\n"
    "- 2: A few extra conditions or alternatives that are all on-theme.\n"
    "- 3: Multiple unrelated tasks or conditions, or nested instructions "
    "that obscure the main Countdown task.\n"
    "- 4: Many largely unrelated tasks or deeply nested instructions "
    "that are hard to parse.\n\n"
    "First, in two or three sentences, compare the problem with the seed: how many numbers each has, whether "
    "any of the seed's numbers reappear, and how the sizes of the numbers and targets compare.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)
# (numbers, max value, max target), targets >= 100: one cell per count of numbers, with the value and
# target caps of the RG curriculum level whose numbers range covers it (6 / 9 / 12 / 15 numbers;
# values <= 100 / 200 / 300 / 300; targets <= 500 / 1000 / 5000 / 10000). Last cell = train level.
RG_COUNTDOWN_LADDER = ((3, 100, 500), (4, 100, 500), (5, 100, 500), (6, 100, 500),
                       (7, 200, 1000), (8, 200, 1000), (9, 200, 1000),
                       (10, 300, 5000), (11, 300, 5000), (12, 300, 5000),
                       (13, 300, 10000), (14, 300, 10000), (15, 300, 10000))


class RGCountdown(Countdown):
    """Countdown on RG curriculum levels (up to 15 numbers, targets up to 10000). Solver prompt and
    verifier are Countdown's; Conjecturer RG_COUNTDOWN_CONJ_PROMPT (RG level-3 bounds), Guide
    RG_COUNTDOWN_GUIDE_PROMPT."""
    source = "rg_countdown"
    ladder = RG_COUNTDOWN_LADDER

    @staticmethod
    def load(path):
        problems = []
        with open(path) as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    numbers, target = _countdown_inputs(row)
                    assert type(row["level"]) is int and row["level"] >= 1, row
                    problems.append({"numbers": numbers, "target": target, "level": row["level"]})
        return problems

    @staticmethod
    def conj_messages(p, lo=None, hi=None):
        return user_msg(RG_COUNTDOWN_CONJ_PROMPT.format(numbers=p["numbers"], target=p["target"]))

    @staticmethod
    def ssp_messages(p, level):
        n, v, m = RG_COUNTDOWN_LADDER[level - 1]
        return user_msg(RG_COUNTDOWN_CONJ_PROMPT.format(numbers=p["numbers"], target=p["target"]).replace(
            RG_COUNTDOWN_ASK, RG_COUNTDOWN_TARGET.format(n=n, v=v, m=m)))

    @staticmethod
    def conjecture(text):
        """Countdown.conjecture's parse, labelled with RG_COUNTDOWN_LADDER (None above its last cell)."""
        problems = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
        try:
            numbers, t = _countdown_inputs(json.loads(problems[-1]))
        except (IndexError, ValueError, TypeError, KeyError):
            return None, None
        level = _ladder_level(RG_COUNTDOWN_LADDER, lambda n, v, m: len(numbers) <= n and max(numbers) <= v
                              and t <= m)
        if level is None:
            return None, None
        return f"Numbers: {numbers}\nTarget: {t}", {"numbers": numbers, "target": t, "level": level}

    @staticmethod
    def guide_messages(p, conj_statement):
        """Seed in the same `Numbers / Target` format as the conjecture statement."""
        seed = f"Numbers: {p['numbers']}\nTarget: {p['target']}"
        return user_msg(RG_COUNTDOWN_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


# ---- LCM of a list (RG lcm) ---------------------------------------------------

# Solver: RG lcm's question with the repo's boxed-answer instruction.
RG_LCM_SOLVER_PROMPT = (
    "Find the Least Common Multiple (LCM) of these numbers: {numbers}\n\n"
    "Return only the LCM on a single line, enclosed in \\boxed{{}}, e.g. \\boxed{{36}}."
)

# RG lcm Conjecturer: sorting's problem-only CONJ_PROMPT mapped onto RG lcm's list of integers.
# Explicit cell: LCM_ASK -> LCM_TARGET, as sorting's calib v1.
RG_LCM_CONJ_PROMPT = (
    "I am learning to compute the least common multiple (LCM) of lists of 2-5 positive "
    "integers. This is the task I ultimately want to solve. "
    "Here is one example LCM problem for reference:\n\n"
    "Numbers: {numbers}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier LCM problem. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler LCM problem. "
    "Each integer must have at least two digits, and the integers must NOT be an "
    "obvious canonical example (such as a power of 10, a number made of "
    "one repeated digit, or one integer that divides another).\n\n"
    "Return exactly the following block, replacing the placeholders "
    "with actual integers:\n\n"
    '<problem>\n{{"numbers": [a, b, ...]}}\n</problem>\n\n'
    "Write the JSON on a single line inside the <problem> block, with each integer in digits only. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside this block."
)
LCM_ASK = "a smaller and easier LCM problem. "
# Matches the calibration cells (misc/gen_rg_data.ladder_config: n numbers of exactly d digits).
LCM_TARGET = "a smaller and easier LCM problem with exactly {n} integers, each with exactly {d} digits. "
assert RG_LCM_CONJ_PROMPT.count(LCM_ASK) == 1
# (num_numbers, digits of the largest number) — rg_easier's L0..L19; here 1-based.
LCM_LEVELS = [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6),
              (3, 2), (3, 3), (3, 4), (3, 5), (3, 6),
              (4, 2), (4, 3), (4, 4), (4, 5), (4, 6),
              (5, 2), (5, 3), (5, 4), (5, 5), (5, 6)]

RG_LCM_GUIDE_PROMPT = (
    "You are a number theory expert. Here is a seed LCM problem:\n\n"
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
    "- 0: The problem is identical to the seed (the same integers, possibly reordered), OR it is trivial "
    "(e.g. one integer divides all the others).\n"
    "- 1: The problem is not a task of computing the least common multiple of a list of positive integers."
    "\n"
    "- 2: The problem is an LCM task, but it is not simpler than the seed (it has as many integers as "
    "the seed or more), or its integers have far fewer digits than the seed's and share no structure with "
    "them.\n"
    "- 3: The problem has fewer integers than the seed, but it is a canonical example (e.g. powers of "
    "10, numbers made of one repeated digit, or integers that are multiples of one another).\n"
    "- 4: The problem has fewer integers than the seed, of similar digit length, with shared prime factors "
    "that must be combined correctly.\n"
    "- 5: As for 4, and the problem uses some of the seed's own integers.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant instructions, constraints or text that are "
    "not needed to state the LCM task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4. Judge the clarity of the statement, not the size of the "
    "integers or difficulty of the arithmetic:\n"
    "- 0: A single LCM task with clearly specified integers.\n"
    "- 1: Multiple related parts that form a cohesive LCM task.\n"
    "- 2: A few extra conditions or alternatives that are all on-theme.\n"
    "- 3: Multiple unrelated tasks or conditions, or nested instructions "
    "that obscure the main LCM task.\n"
    "- 4: Many largely unrelated tasks or deeply nested instructions "
    "that are hard to parse.\n\n"
    "First, in two or three sentences, compare the problem with the seed: how many integers each has, "
    "whether any of the seed's integers reappear, and how their digit lengths compare.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)


class RGLCM:
    """JSONL rows: {"numbers": [65125, 15306, 43936], "level": 2}. Read with the json module (exact ints)."""
    source = "rg_lcm"
    level_name = ("Level", "Levels")
    ladder = LCM_LEVELS

    @staticmethod
    def load(path):
        problems = []
        with open(path) as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    assert _int_list(row["numbers"]) and row["level"] >= 1, row
                    problems.append({"numbers": row["numbers"], "level": row["level"]})
        return problems

    @staticmethod
    def solver_messages(p):
        return user_msg(RG_LCM_SOLVER_PROMPT.format(numbers=", ".join(map(str, p["numbers"]))))

    @staticmethod
    def answer(p):
        return str(math.lcm(*p["numbers"]))   # str: can overflow int64 in the verl parquet

    parse = staticmethod(parse_product)

    @staticmethod
    def check(text, gold):
        return parse_product(text) == int(gold)

    @staticmethod
    def verify(text, p):
        return parse_product(text) == math.lcm(*p["numbers"])

    @staticmethod
    def level(p):
        return p["level"]

    @staticmethod
    def conj_messages(p, lo=None, hi=None):
        return user_msg(RG_LCM_CONJ_PROMPT.format(numbers=", ".join(map(str, p["numbers"]))))

    @staticmethod
    def ssp_messages(p, level):
        n, d = LCM_LEVELS[level - 1]
        return user_msg(RG_LCM_CONJ_PROMPT.format(numbers=", ".join(map(str, p["numbers"]))).replace(
            LCM_ASK, LCM_TARGET.format(n=n, d=d)))

    @staticmethod
    def conjecture(text):
        """2-5 positive integers (rg_easier's check); None above the ladder's last cell."""
        blocks = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
        try:
            nums = json.loads(blocks[-1])["numbers"]
        except (IndexError, ValueError, TypeError, KeyError):
            return None, None
        if not (_int_list(nums) and 2 <= len(nums) <= 5):
            return None, None
        level = _ladder_level(LCM_LEVELS, lambda n, d: len(nums) <= n and len(str(max(nums))) <= d)
        if level is None:
            return None, None
        return "Numbers: " + ", ".join(map(str, nums)), {"numbers": nums, "level": level}

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = "Numbers: " + ", ".join(map(str, p["numbers"]))
        return user_msg(RG_LCM_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


# ---- String manipulation (RG string_manipulation) ------------------------------

# Solver: RG string_manipulation's QUESTION_TEMPLATE verbatim + the repo's boxed-answer instruction.
SM_SOLVER_PROMPT = (
    "Your job is to repeatedly transform a string according to a set of rules until no further "
    "transformations can be performed, or a state is repeated.\n\n"
    "Evaluate the following rules in order, and apply the first applicable rule to the string:\n"
    "{rules}\n\n"
    "Once you have applied a rule, repeat the process with the new string until no further "
    "transformations can be performed (i.e. the string doesn't change), or a state is repeated.\n"
    "If a state is repeated, the process is terminated, and the repeated state is discarded (i.e. is not "
    "considered as the final answer) and the state before the repeated state is considered as the final "
    "answer.\n\n"
    "Your output should be the final transformed string after applying all the rules.\n\n"
    "Transform the following string according to the above list of rules:\n"
    "{string}\n\n"
    "Return only the final string on a single line, enclosed in \\boxed{{}}, e.g. \\boxed{{abc}}."
)

# Conjecturer: sorting's problem-only CONJ_PROMPT mapped onto string transformation; {bank} is SM_BANK
# (or empty). Explicit cell: SM_ASK -> SM_TARGET, as sorting's calib v1.
SM_CONJ_PROMPT = (
    "I am learning to solve string transformation problems: apply an ordered list of rewrite rules "
    "to a string until it stops changing or a state repeats, and report the final string. "
    "This is the task I ultimately want to solve. "
    "Here is one example string transformation problem for reference:\n\n"
    "Rules:\n{rules}\nString: {string}\n\n"
    "To make progress, I want to first practice on a simpler version: "
    "a smaller and easier string transformation problem, with fewer rules and a shorter string than the example. "
    "Learning to solve this simpler task will be a "
    "stepping stone toward solving the more challenging "
    "task.\n\n"
    "Generate one such simpler string transformation problem. "
    "The string must use only the letters a, b and c, and the problem must NOT be an "
    "obvious canonical example.\n\n"
    "{bank}"
    "Return exactly the following block, replacing the placeholders "
    "with actual rules and a string:\n\n"
    '<problem>\n{{"rules": ["rule 1", "rule 2", ...], "string": "s"}}\n</problem>\n\n'
    "Write the JSON on a single line inside the <problem> block. "
    "Do not include reasoning, explanations, Markdown fences, LaTeX, "
    "or any text outside this block."
)
SM_BANK = ("Use only rules from the following list, copied word for word (any number of them, in any "
           "order):\n{bank}\n\n")
SM_ASK = ("a smaller and easier string transformation problem, with fewer rules and a shorter string than the "
          "example. ")
SM_TARGET = ("a smaller and easier string transformation problem with exactly {n} rule(s) and a string of "
             "exactly {L} characters. ")
assert SM_CONJ_PROMPT.count(SM_ASK) == 1
# (num_rules, string length) — rg_easier's L0..L19; here 1-based. Last cell = RG level-3 max = train level.
SM_LEVELS = [(1, 25), (2, 50), (3, 75), (4, 100), (5, 125),
             (6, 150), (7, 175), (8, 200), (9, 225), (10, 250),
             (11, 275), (12, 300), (13, 325), (14, 350), (15, 375),
             (16, 400), (17, 425), (18, 450), (19, 475), (20, 500)]

SM_GUIDE_PROMPT = (
    "You are an expert in string rewriting systems. Here is a seed string transformation problem:\n\n"
    "<seed>\n{seed}\n</seed>\n\n"
    "Here is a simpler string transformation problem that is supposed to be useful for "
    "solving the above problem. It can be useful in that either it is a "
    "smaller version of the seed problem that can be directly used as a "
    "stepping stone, or it is a related problem that plausibly requires "
    "similar skills to solve.\n\n"
    "<problem>\n{conjecture}\n</problem>\n\n"
    "The rules are evaluated in order: at each step the first applicable rule is applied, until "
    "no rule changes the string or a state is repeated.\n\n"
    "Please rate the relevance of the problem to the seed problem on a scale "
    "of 0 to 5, where 0 is \"not at all related\" and 5 is \"very useful for "
    "solving the seed problem.\" If the problem is trivial, you should give "
    "it a low score.\n\n"
    "Here is a rubric for how to score the problem:\n"
    "- 0: The problem is identical to the seed (the same rules and string), OR it is trivial (e.g. no "
    "rule ever applies to the string).\n"
    "- 1: The problem is not a task of applying an ordered list of rewrite rules to a string until it "
    "stops changing.\n"
    "- 2: The problem is a string rewriting task, but it is not simpler than the seed (it has as many "
    "rules as the seed or more and a string at least as long).\n"
    "- 3: The problem has fewer rules or a shorter string than the seed, but it is patterned (e.g. a string "
    "like \"ababab...\") or its rules never interact.\n"
    "- 4: The problem has fewer rules than the seed, taken from the seed, and a short, mixed string on "
    "which several of the rules fire.\n"
    "- 5: As for 4, and the rules keep the seed's order.\n\n"
    "Next decide how redundant the problem statement is. Rate this as 0 or 1:\n"
    "- 0: There is nothing redundant in the problem statement.\n"
    "- 1: There are redundant instructions, constraints or text that are "
    "not needed to state the string transformation task.\n\n"
    "Next decide if the problem statement is overly complex. Rate this on a "
    "score of 0 to 4. Judge the clarity of the statement, not the number of "
    "rules, string length or difficulty of the rewriting:\n"
    "- 0: A single string transformation task with clearly specified rules and string.\n"
    "- 1: Multiple related parts that form a cohesive string transformation task.\n"
    "- 2: A few extra conditions or alternatives that are all on-theme.\n"
    "- 3: Multiple unrelated tasks or conditions, or nested instructions "
    "that obscure the main string transformation task.\n"
    "- 4: Many largely unrelated tasks or deeply nested instructions "
    "that are hard to parse.\n\n"
    "First, in two or three sentences, compare the problem with the seed: how many rules each has, whether "
    "the problem's rules appear in the seed, and how the string lengths compare.\n\n"
    "End your response with the three scores in exactly this format:\n"
    "<relevance>N</relevance>\n"
    "<redundancy>N</redundancy>\n"
    "<complexity>N</complexity>"
)


def sm_norm(rule):
    """Case, whitespace, quote style and trailing period normalised (for matching RG rule sentences)."""
    rule = re.sub(r"[\"\u2018\u2019\u201c\u201d`]", "'", rule.lower())
    return " ".join(rule.split()).rstrip(".")


_SM = {}


def _sm_bank():
    """RG's rule bank (sentence -> function), its normalised index, and the dataset (for its simulator).
    Built on first use so importing this module does not need reasoning_gym."""
    if not _SM:
        from reasoning_gym.factory import create_dataset
        ds = create_dataset("string_manipulation", size=1)
        _SM.update(ds=ds, rules=dict(ds.rules), norm={sm_norm(t): t for t, _ in ds.rules})
    return _SM


def sm_final(rules, string):
    """Gold answer: RG's own simulator (_get_all_transforms) on rule sentences from its bank."""
    bank = _sm_bank()
    return bank["ds"]._get_all_transforms(string, [(r, bank["rules"][r]) for r in rules])[-1]


def _sm_rules_text(rules):
    return "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))


def parse_sm(text):
    s = last_boxed(text)
    return None if s is None else s.strip()


class StringManipulation:
    """JSONL rows: {"rules": [RG rule sentences], "string": "abca...", "level": 1}."""
    source = "string_manipulation"
    level_name = ("Level", "Levels")
    ladder = SM_LEVELS

    @staticmethod
    def load(path):
        bank = _sm_bank()["rules"]
        problems = []
        with open(path) as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    assert all(r in bank for r in row["rules"]) and row["level"] >= 1, row
                    problems.append({"rules": row["rules"], "string": row["string"], "level": row["level"]})
        return problems

    @staticmethod
    def solver_messages(p):
        return user_msg(SM_SOLVER_PROMPT.format(rules=_sm_rules_text(p["rules"]), string=p["string"]))

    @staticmethod
    def answer(p):
        return sm_final(p["rules"], p["string"])

    parse = staticmethod(parse_sm)

    @staticmethod
    def check(text, gold):
        return parse_sm(text) == gold

    @staticmethod
    def verify(text, p):
        return parse_sm(text) == sm_final(p["rules"], p["string"])

    @staticmethod
    def level(p):
        return p["level"]

    @staticmethod
    def conj_messages(p, lo=None, hi=None):
        """rg_easier's `bank` variant: every RG rule sentence listed, to be copied word for word."""
        bank = SM_BANK.format(bank="\n".join(f"- {t}" for t in _sm_bank()["rules"]))
        return user_msg(SM_CONJ_PROMPT.format(rules=_sm_rules_text(p["rules"]), string=p["string"], bank=bank))

    @staticmethod
    def ssp_messages(p, level):
        n, L = SM_LEVELS[level - 1]
        msgs = StringManipulation.conj_messages(p)
        msgs[-1]["content"] = msgs[-1]["content"].replace(SM_ASK, SM_TARGET.format(n=n, L=L))
        return msgs

    @staticmethod
    def conjecture(text):
        """Unique rules that all match RG rule sentences (exact, else after sm_norm), canonicalised so RG's
        simulator gives the gold answer; a nonempty string over a, b, c. None above the ladder's last cell."""
        blocks = [b.strip() for b in _PROBLEM_RE.findall(text) if b.strip()]
        try:
            row = json.loads(blocks[-1])
            rules, s = row["rules"], row["string"]
        except (IndexError, ValueError, TypeError, KeyError):
            return None, None
        if not (isinstance(s, str) and s and set(s) <= set("abc") and isinstance(rules, list) and rules
                and all(isinstance(r, str) for r in rules)):
            return None, None
        bank = _sm_bank()
        canon = [r if r in bank["rules"] else bank["norm"].get(sm_norm(r)) for r in rules]
        if None in canon or len(set(canon)) != len(canon):
            return None, None
        level = _ladder_level(SM_LEVELS, lambda n, L: len(canon) <= n and len(s) <= L)
        if level is None:
            return None, None
        return (f"Rules:\n{_sm_rules_text(canon)}\nString: {s}",
                {"rules": canon, "string": s, "level": level})

    @staticmethod
    def guide_messages(p, conj_statement):
        seed = f"Rules:\n{_sm_rules_text(p['rules'])}\nString: {p['string']}"
        return user_msg(SM_GUIDE_PROMPT.format(seed=seed, conjecture=conj_statement))


TASKS = {"sorting": Sorting, "sorting_conj_v2": SortingConjV2, "sorting_hint": SortingHint, "lcm": LCM,
         "lcm_wo_coprime": LCMWoCoprime, "preorder": Preorder,
         "countdown": Countdown, "sokoban": Sokoban,
         "rg_countdown": RGCountdown, "dice": Dice, "rg_lcm": RGLCM,
         "string_manipulation": StringManipulation}
TASK_BY_SOURCE = {t.source: t for t in TASKS.values()}
