"""Count solvable Sokoban problems in an SGS synthetic.jsonl file.

Usage: python -m misc.verify_sokoban_sgs_data PATH
"""

import argparse
import json
from pathlib import Path

import numpy as np
from reasoning_gym.games.contrib.sokoban.src.astar import solve_astar
from reasoning_gym.games.sokoban import SokobanConfig, SokobanDataset


SOKOBAN = SokobanDataset(SokobanConfig())


def is_solvable(board):
    """Use Reasoning Gym's A* solver and game scorer on the board."""
    if not isinstance(board, list) or not board:
        raise ValueError("board must be a nonempty list of rows")
    if any(not isinstance(row, str) for row in board):
        raise ValueError("board rows must be strings")
    rows = [row.replace(" ", "") for row in board]
    width = len(rows[0])
    height = len(rows)
    if width == 0 or width > 20 or height > 20:
        raise ValueError("board dimensions must be between 1 and 20")
    for row in rows:
        if len(row) != width:
            raise ValueError("board rows must have the same width")

    matrix = np.array([list(row) for row in rows])
    solution, _ = solve_astar(matrix, max_depth=80)
    if solution is None:
        return False

    entry = {"metadata": {"gamestr": "\n".join(rows)}}
    return SOKOBAN.score_answer(solution, entry) == 1.0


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
                board = problem["board"]
                if type(iteration) is not int or iteration < 1:
                    raise ValueError("iteration must be a positive integer")
                if not isinstance(board, list) or not board or any(
                        not isinstance(board_row, str) for board_row in board):
                    raise ValueError("board must be a nonempty list of rows")
                is_problem_solvable = is_solvable(board)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
                print(f"line {line_number}: malformed problem: {error}")
                malformed_rows += 1
                continue

            well_formed += 1
            if is_problem_solvable:
                solvable += 1
            if iteration not in iteration_counts:
                iteration_counts[iteration] = {"total": 0, "solvable": 0}
            iteration_counts[iteration]["total"] += 1
            if is_problem_solvable:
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
