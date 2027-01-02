"""Generate Sokoban JSONL data from ReasoningGym.

Example:
    python -m misc.gen_sokoban_data --levels 1 --n 1
"""

import argparse
import json
from pathlib import Path

from reasoning_gym.factory import create_dataset


# Each level is (board width and height, number of boxes, maximum depth).
LEVELS = [
    (6, 1, 12),
    (7, 1, 20),
    (8, 2, 30),
    (9, 2, 45),
    (8, 3, 45),
    (10, 4, 65),
    (10, 6, 80),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", required=True,
                        help="difficulty levels to include (1-7)")
    parser.add_argument("--n", type=int, required=True, help="total number of samples")
    parser.add_argument("--out", type=Path, default=Path("data/sokoban"),
                        help="output directory or JSONL file (default: data/sokoban)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.n <= 0:
        parser.error("--n must be greater than zero")
    if len(set(args.levels)) != len(args.levels):
        parser.error("--levels cannot contain duplicates")
    for level in args.levels:
        if level < 1 or level > len(LEVELS):
            parser.error("--levels must be between 1 and 7")
    if args.n % len(args.levels) != 0:
        parser.error("--n must be a multiple of the number of selected levels")

    samples_per_level = args.n // len(args.levels)
    rows = []
    for level in args.levels:
        size, boxes, depth = LEVELS[level - 1]
        dataset = create_dataset(
            "sokoban",
            min_w=size,
            max_w=size,
            min_h=size,
            max_h=size,
            min_boxes=boxes,
            max_boxes=boxes,
            seed=args.seed + level,
            max_depth=depth,
            size=samples_per_level,
        )
        for sample in dataset:
            board = []
            for line in sample["metadata"]["gamestr"].strip().splitlines():
                board.append("".join(line.split()))
            rows.append({"board": board, "level": level, "solution": sample["answer"]})

    if args.out.suffix == ".jsonl":
        output_file = args.out
        output_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        level_names = "-".join(str(level) for level in args.levels)
        output_file = args.out / f"sokoban_{args.n}_L{level_names}.jsonl"
    with output_file.open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")

    print(f"Wrote {len(rows)} samples to {output_file}")


if __name__ == "__main__":
    main()
