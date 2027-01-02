"""Generate a Countdown JSONL dataset with Reasoning Gym.

Example:
    python -m misc.gen_countdown_data --levels 2 --n 1
"""

import argparse
import json
from pathlib import Path

from reasoning_gym.factory import create_dataset


MAX_NUMBERS = 50
MAX_TARGET = 10000
LEVELS = [(level, level, 100, MAX_TARGET) for level in range(2, MAX_NUMBERS + 1)]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--levels", required=True, help="levels to use, separated by commas; for example: 1,3,5")
parser.add_argument("--n", type=int, required=True, help="total number of samples")
parser.add_argument("--out", default="data/countdown", help="output directory or JSONL file")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

try:
    levels = [int(level) for level in args.levels.split(",")]
except ValueError:
    parser.error("--levels must be numbers separated by commas")

if not levels or len(set(levels)) != len(levels) or min(levels) < 2 or max(levels) > MAX_NUMBERS:
    parser.error(f"--levels must contain different levels from 2 to {MAX_NUMBERS}")
if args.n <= 0:
    parser.error("--n must be greater than zero")
if args.n % len(levels) != 0:
    parser.error("--n must divide evenly across the selected levels")

samples_per_level = args.n // len(levels)
rows = []

for level in levels:
    min_numbers, max_numbers, max_value, max_target = LEVELS[level - 2]
    dataset = create_dataset(
        "countdown",
        min_numbers=min_numbers,
        max_numbers=max_numbers,
        min_value=1,
        max_value=max_value,
        min_target=1,
        max_target=max_target,
        operators=("+", "-", "*", "/"),
        seed=args.seed + level,
        size=samples_per_level,
    )

    for index in range(samples_per_level):
        entry = dataset[index]
        rows.append({
            "numbers": sorted(entry["metadata"]["numbers"]),
            "target": entry["metadata"]["target"],
            "level": level,
            "solution": entry["answer"],
        })

out = Path(args.out)
if out.suffix == ".jsonl":
    output_file = out
    output_file.parent.mkdir(parents=True, exist_ok=True)
else:
    out.mkdir(parents=True, exist_ok=True)
    level_names = "-".join(str(level) for level in levels)
    output_file = out / f"countdown_{args.n}_L{level_names}.jsonl"

with output_file.open("w") as file:
    for row in rows:
        file.write(json.dumps(row) + "\n")

print(f"Wrote {len(rows)} samples to {output_file}")
