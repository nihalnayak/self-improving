"""Generate Countdown JSONL using the vendored ReasoningGym dataset and curriculum.

Curriculum levels 1–5 map to ReasoningGym's global curriculum levels 0–4.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "reasoning-gym-main"))

from reasoning_gym.coaching.base_curriculum import DefaultCurriculumContext
from reasoning_gym.factory import create_dataset
from reasoning_gym.games.countdown import CountdownCurriculum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", required=True, help="ReasoningGym curriculum levels 1–5, comma-separated")
    parser.add_argument("--n", type=int, required=True, help="total number of samples")
    parser.add_argument("--out", default="data/countdown", help="output directory or JSONL file")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        levels = [int(level) for level in args.levels.split(",")]
    except ValueError:
        parser.error("--levels must be numbers separated by commas")

    if not levels or len(set(levels)) != len(levels) or min(levels) < 1 or max(levels) > 5:
        parser.error("--levels must contain different levels from 1 to 5")
    if args.n <= 0:
        parser.error("--n must be greater than zero")
    if args.n % len(levels) != 0:
        parser.error("--n must divide evenly across the selected levels")

    samples_per_level = args.n // len(levels)
    curriculum = CountdownCurriculum()
    rows = []

    for level in levels:
        curriculum.set_global_level(level - 1)
        config = curriculum.generate_configuration(
            defaults={"seed": args.seed + level, "size": samples_per_level},
            context=DefaultCurriculumContext(),
        )
        dataset = create_dataset("countdown", **asdict(config))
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
        output_file = out / f"countdown_{args.n}_RG_L{level_names}.jsonl"

    with output_file.open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")

    print(f"Wrote {len(rows)} samples to {output_file}")


if __name__ == "__main__":
    main()
