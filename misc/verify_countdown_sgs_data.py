"""Count solvable Countdown problems in an SGS synthetic.jsonl file.

Usage: python -m misc.verify_countdown_sgs_data PATH
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from reasoning_gym.games.countdown import CountdownConfig, CountdownDataset


COUNTDOWN = CountdownDataset(CountdownConfig())


def expression_for_target(numbers, target):
    """Find an expression using each input once, or return None."""
    items = [(Fraction(number), str(number)) for number in numbers]
    return search_numbers(items, Fraction(target), set())


def search_numbers(items, target, checked_states):
    """Combine pairs until one value remains."""
    if len(items) == 1:
        value, expression = items[0]
        return expression if value == target else None

    state = tuple(sorted(value for value, _ in items))
    if state in checked_states:
        return None
    checked_states.add(state)

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            left, left_expression = items[i]
            right, right_expression = items[j]
            remaining = [item for k, item in enumerate(items) if k != i and k != j]

            results = [
                (left + right, f"({left_expression} + {right_expression})"),
                (left - right, f"({left_expression} - {right_expression})"),
                (right - left, f"({right_expression} - {left_expression})"),
                (left * right, f"({left_expression} * {right_expression})"),
            ]
            if right != 0:
                results.append((left / right, f"({left_expression} / {right_expression})"))
            if left != 0:
                results.append((right / left, f"({right_expression} / {left_expression})"))

            for value, expression in results:
                next_items = remaining + [(value, expression)]
                answer = search_numbers(next_items, target, checked_states)
                if answer is not None:
                    return answer
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="SGS synthetic.jsonl file")
    args = parser.parse_args()

    rows_read = 0
    well_formed = 0
    solvable = 0
    malformed_rows = 0
    iteration_counts = {}

    with args.path.open() as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            rows_read += 1
            try:
                row = json.loads(line)
                iteration = row["iter"]
                problem = row["synthetic"]
                numbers = problem["numbers"]
                target = problem["target"]
                if type(iteration) is not int or iteration < 1:
                    raise ValueError("iteration must be a positive integer")
                if not isinstance(numbers, list) or len(numbers) < 2:
                    raise ValueError("numbers must be a list with at least two entries")
                if any(type(number) is not int or number <= 0 for number in numbers):
                    raise ValueError("Countdown numbers must be positive integers")
                if type(target) is not int or target <= 0:
                    raise ValueError("Countdown target must be a positive integer")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                print(f"line {line_number}: malformed problem: {error}")
                malformed_rows += 1
                continue

            witness = expression_for_target(numbers, target)
            entry = {"metadata": {"numbers": numbers, "target": target}}
            is_solvable = witness is not None and COUNTDOWN.score_answer(witness, entry) == 1.0
            well_formed += 1
            if is_solvable:
                solvable += 1
            if iteration not in iteration_counts:
                iteration_counts[iteration] = {"total": 0, "solvable": 0}
            iteration_counts[iteration]["total"] += 1
            if is_solvable:
                iteration_counts[iteration]["solvable"] += 1

    print(f"File: {args.path}")
    print(f"Total rows: {rows_read}")
    print(f"Well-formed problems checked: {well_formed}")
    print(f"Malformed problem rows: {malformed_rows}")
    print(f"Solvable samples: {solvable}")
    print(f"Unsolvable samples: {well_formed - solvable}")
    if well_formed:
        print(f"Solvable rate: {solvable / well_formed:.1%}")
    print("By iteration:")
    for iteration in sorted(iteration_counts):
        count = iteration_counts[iteration]["total"]
        count_solvable = iteration_counts[iteration]["solvable"]
        rate = count_solvable / count if count else 0
        print(f"  Iteration {iteration}: {count_solvable}/{count} solvable ({rate:.1%})")


if __name__ == "__main__":
    main()
