"""Check Sokoban JSONL questions (q) or questions and answers (qa).

Usage: python -m misc.verify_sokoban_data PATH q
       python -m misc.verify_sokoban_data PATH qa
"""

import argparse
import json
from pathlib import Path


# (board size, number of boxes)
LEVELS = [(6, 1), (7, 1), (8, 2), (9, 2), (8, 3), (10, 4), (10, 6)]
MOVES = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}


def check_question(row):
    level = row.get("level")
    if type(level) is not int or not 1 <= level <= len(LEVELS):
        raise ValueError("level must be an integer from 1 to 7")
    size, box_count = LEVELS[level - 1]
    board = row.get("board")
    if not isinstance(board, list) or len(board) != size:
        raise ValueError("board has the wrong height for this level")
    if any(not isinstance(line, str) or len(line) != size for line in board):
        raise ValueError("board must be square and match this level's size")
    if any(cell not in "+-*%@X$" for line in board for cell in line):
        raise ValueError("board contains an unknown tile")
    tiles = "".join(board)
    if tiles.count("*") + tiles.count("%") != 1:
        raise ValueError("board must have exactly one player")
    if tiles.count("@") + tiles.count("$") != box_count:
        raise ValueError("board has the wrong number of boxes for this level")
    if tiles.count("X") + tiles.count("%") + tiles.count("$") != box_count:
        raise ValueError("board must have one goal per box")
    if any(not line.startswith("+") or not line.endswith("+") for line in board):
        raise ValueError("each board row must be enclosed by walls")
    if any(cell != "+" for cell in board[0] + board[-1]):
        raise ValueError("top and bottom board edges must be walls")


def check_answer(row):
    solution = row.get("solution")
    if not isinstance(solution, str) or any(move not in MOVES for move in solution):
        raise ValueError("solution must contain only U, D, L, and R")

    board = row["board"]
    walls = set()
    goals = set()
    boxes = set()
    player = None
    for y, line in enumerate(board):
        for x, tile in enumerate(line):
            if tile == "+":
                walls.add((x, y))
            elif tile in "X%$":
                goals.add((x, y))
            if tile in "@$":
                boxes.add((x, y))
            if tile in "*%":
                player = (x, y)

    for move in solution:
        dx, dy = MOVES[move]
        next_position = (player[0] + dx, player[1] + dy)
        if next_position in walls:
            continue
        if next_position in boxes:
            box_destination = (next_position[0] + dx, next_position[1] + dy)
            if box_destination in walls or box_destination in boxes:
                continue
            boxes.remove(next_position)
            boxes.add(box_destination)
        player = next_position

    if not boxes <= goals:
        raise ValueError("solution does not put every box on a goal")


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
            except (json.JSONDecodeError, ValueError, TypeError, KeyError, AttributeError) as error:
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
