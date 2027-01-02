"""Check Countdown JSONL questions (q) or questions and answers (qa).

Usage: python -m misc.verify_countdown_data PATH q
       python -m misc.verify_countdown_data PATH qa
"""

import argparse
import ast
import json
from pathlib import Path


MAX_NUMBERS = 50
MAX_TARGET = 10000


def expression_value(node):
    """Evaluate only numbers and the four Countdown arithmetic operators."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -expression_value(node.operand)
    if isinstance(node, ast.BinOp):
        left = expression_value(node.left)
        right = expression_value(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and right != 0:
            return left / right
    raise ValueError("unsupported arithmetic expression")


def check_question(row):
    if type(row.get("level")) is not int or not 2 <= row["level"] <= MAX_NUMBERS:
        raise ValueError(f"level must be an integer from 2 to {MAX_NUMBERS}")
    numbers = row.get("numbers")
    target = row.get("target")
    if not isinstance(numbers, list) or len(numbers) != row["level"]:
        raise ValueError("number of Countdown inputs must match the level")
    if any(type(number) is not int or not 1 <= number <= 100 for number in numbers):
        raise ValueError("numbers are outside this level's range")
    if type(target) is not int or not 1 <= target <= MAX_TARGET:
        raise ValueError("target is outside this level's range")


def check_answer(row):
    solution = row.get("solution")
    if not isinstance(solution, str):
        raise ValueError("missing solution string")
    tree = ast.parse(solution, mode="eval")
    used_numbers = [node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and type(node.value) is int]
    if sorted(used_numbers) != sorted(row["numbers"]):
        raise ValueError("solution must use each supplied number exactly once")
    if abs(expression_value(tree.body) - row["target"]) > 0.000000001:
        raise ValueError("solution does not equal the target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="JSONL file to check")
    parser.add_argument("mode", choices=("q", "qa"), help="check questions or questions and answers")
    args = parser.parse_args()
    total_rows = 0
    valid_rows = 0
    level_counts = {}
    with args.path.open() as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            total_rows += 1
            try:
                row = json.loads(line)
                check_question(row)
                if args.mode == "qa":
                    check_answer(row)
            except (json.JSONDecodeError, ValueError, TypeError, KeyError, SyntaxError, AttributeError) as error:
                print(f"line {line_number}: {error}")
                continue
            valid_rows += 1
            level = row["level"]
            level_counts[level] = level_counts.get(level, 0) + 1

    print(f"File: {args.path}")
    print(f"Mode: {args.mode}")
    print(f"Rows checked: {total_rows}")
    print(f"Rows passed: {valid_rows}")
    print(f"Rows failed: {total_rows - valid_rows}")
    print("Passing rows by level:")
    for level in sorted(level_counts):
        print(f"  Level {level}: {level_counts[level]}")
    if valid_rows != total_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
