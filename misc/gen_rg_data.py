"""Generate unique, solution-checked Reasoning Gym JSONL for SGS.

One invocation writes one dataset. Rows match TASKS[task].load, with an additional
`solution` field (RG's answer) retained for auditing (not shown to the Solver).
--levels-from picks what the 1-based `level` field indexes:
    table4  countdown / sokoban: the Table 4 anchors shared with misc.rg_levels_benchmark (default)
    rg      rg_countdown / dice / rg_lcm / string_manipulation: RG curriculum levels 0-3, pinned
            (misc.rg_levels.rg_levels; level g + 1)
    ladder  the same four tasks: calibration ladder cells TASKS[task].ladder (sgs/tasks.py)

From the repository root, after `source env.sh`:
    "$PYTHON" -m misc.gen_rg_data --task countdown --per-level 100 --seed 1 \
        --out data/countdown/countdown_val_1000.jsonl
    "$PYTHON" -m misc.gen_rg_data --task countdown --levels 1,3,5,7,10 --n 1000 \
        --exclude data/countdown/countdown_val_1000.jsonl \
        --out data/countdown/countdown_1000_L1-3-5-7-10.jsonl
    "$PYTHON" -m misc.gen_rg_data --task sokoban --per-level 100 --seed 1 \
        --out data/sokoban/sokoban_val_700.jsonl
    "$PYTHON" -m misc.gen_rg_data --task sokoban --levels 7 --n 1000 \
        --exclude data/sokoban/sokoban_val_700.jsonl \
        --out data/sokoban/sokoban_1000_L7.jsonl

RG curriculum tasks (val 50 per level, seed 1; train 1000 at level 4 = RG level 3, seed 0;
calibration 10 per ladder cell, seed 2), e.g. for dice:
    "$PYTHON" -m misc.gen_rg_data --task dice --levels-from rg --per-level 50 --seed 1 \
        --out data/dice/dice_val_200.jsonl
    "$PYTHON" -m misc.gen_rg_data --task dice --levels-from rg --levels 4 --n 1000 \
        --exclude data/dice/dice_val_200.jsonl --out data/dice/dice_1000_L4.jsonl
    "$PYTHON" -m misc.gen_rg_data --task dice --levels-from ladder --per-level 10 --seed 2 \
        --exclude data/dice/dice_val_200.jsonl data/dice/dice_1000_L4.jsonl \
        --out data/dice/dice_calib_90_ladder_seed2.jsonl

Different seeds alone do not ensure disjoint puzzles; use --exclude for every
training file. Sokoban generation searches for solutions and can be slow.
Reproducibility assumes the same candidates complete within the timeout.
"""

import argparse
import json
import random
import signal
from contextlib import contextmanager
from pathlib import Path

from misc.rg_levels import LEVELS, RG_NAMES, rg_levels
from sgs.tasks import TASKS

RG_TASKS = ("rg_countdown", "dice", "rg_lcm", "string_manipulation")


def ladder_config(task, cell):
    """create_dataset kwargs for one calibration ladder cell (sgs/tasks.py `ladder`)."""
    if task == "rg_countdown":
        n, v, m = cell
        return dict(min_numbers=n, max_numbers=n, min_value=1, max_value=v, min_target=100, max_target=m)
    if task == "dice":   # RG makes the first die exactly max_dice_size
        n, s = cell
        return dict(num_dice=n, max_dice_size=s)
    if task == "rg_lcm":   # n numbers of exactly d digits
        n, d = cell
        return dict(min_numbers=n, max_numbers=n, min_value=10 ** (d - 1), max_value=10 ** d - 1)
    n, L = cell   # string_manipulation
    return dict(min_num_rules=n, max_num_rules=n, min_string_length=L, max_string_length=L)


def level_configs(task, levels_from):
    if levels_from == "table4":
        return LEVELS[task]
    if levels_from == "rg":
        return rg_levels(task)
    return [ladder_config(task, cell) for cell in TASKS[task].ladder]


def problem_row(task, entry):
    """Task problem (without level) from one RG entry."""
    meta = entry["metadata"]
    if task in ("countdown", "rg_countdown"):
        return {"numbers": sorted(meta["numbers"]), "target": meta["target"]}
    if task == "dice":
        return {"dice": [int(d.split("d")[1]) for d in meta["puzzle"]["dice_str"].split(", ")],
                "threshold": meta["puzzle"]["target"]}
    if task == "rg_lcm":
        return {"numbers": meta["numbers"]}
    if task == "string_manipulation":
        return {"rules": meta["selected_rules"], "string": meta["string"]}
    return {"board": ["".join(line.split()) for line in meta["gamestr"].strip().splitlines()]}


def problem_key(task, p):
    """Puzzle identity excludes the reference solution, level label and input order."""
    if task in ("countdown", "rg_countdown"):
        return tuple(sorted(p["numbers"])), p["target"]
    if task == "dice":
        return tuple(sorted(p["dice"])), p["threshold"]
    if task == "rg_lcm":
        return tuple(sorted(p["numbers"]))
    if task == "string_manipulation":
        return tuple(p["rules"]), p["string"]
    return tuple("".join(row.split()) for row in p["board"])


@contextmanager
def generation_timeout(seconds):
    """Bound RG's internal Sokoban retry loop as well as its solution search."""
    def expired(signum, frame):
        raise TimeoutError("Puzzle generation timed out")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def generate(task, levels, counts, seed=0, exclude=(), max_attempts=10000, timeout=60, levels_from="table4"):
    """Build all rows before writing anything; fail if any level cannot be filled."""
    from reasoning_gym.factory import create_dataset

    adapter = TASKS[task]
    configs = level_configs(task, levels_from)
    seen = {problem_key(task, p) for path in exclude for p in adapter.load(path)}
    rows = []
    for level, count in zip(levels, counts):
        level_seed = random.Random(f"{seed}:{task}:{level}").getrandbits(64)
        config = configs[level - 1]
        if task == "string_manipulation" and config["max_num_rules"] < 3:
            # RG's validate() requires >= 3 rules, but its generator samples any count: build with 3, then set it.
            dataset = create_dataset("string_manipulation", **{**config, "min_num_rules": 3, "max_num_rules": 3},
                                     seed=level_seed, size=max_attempts)
            dataset.config.min_num_rules = dataset.config.max_num_rules = config["max_num_rules"]
        else:
            dataset = create_dataset(RG_NAMES.get(task, task), **config, seed=level_seed, size=max_attempts)
        accepted, timed_out = 0, 0
        for index in range(max_attempts):
            try:
                with generation_timeout(timeout):
                    entry = dataset[index]
            except TimeoutError:
                timed_out += 1
                continue
            except ValueError:
                # Countdown can exhaust its internal candidate-generation attempts.
                continue
            p = {**problem_row(task, entry), "level": level}
            key = problem_key(task, p)
            solution = entry["answer"]
            if key in seen or not adapter.verify("\\boxed{" + solution + "}", p):
                continue
            # Skip initially solved Sokoban puzzles, even if a nonempty witness is supplied.
            if task == "sokoban" and not any("@" in row for row in p["board"]):
                continue
            seen.add(key)
            rows.append({**p, "solution": solution})
            accepted += 1
            if accepted % 100 == 0 or accepted == count:
                print(f"{task} L{level}: {accepted}/{count} puzzles, {index + 1} attempts, {timed_out} timeouts", flush=True)
            if accepted == count:
                break
        if accepted != count:
            raise RuntimeError(f"{task} L{level}: generated {accepted}/{count} unique valid puzzles "
                               f"after {max_attempts} attempts ({timed_out} timed out)")
    return rows


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=("countdown", "sokoban", *RG_TASKS), required=True)
    parser.add_argument("--levels-from", choices=("table4", "rg", "ladder"), default="table4",
                        help="table4: countdown/sokoban only; rg / ladder: the RG curriculum tasks only")
    parser.add_argument("--levels", help="comma-separated anchor levels; default: all levels")
    parser.add_argument("--n", type=positive_int, help="total rows balanced across levels; overrides --per-level")
    parser.add_argument("--per-level", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", type=Path, nargs="+", default=[], help="JSONL files of puzzles to exclude")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-attempts", type=positive_int, default=10000, help="candidate limit per level")
    parser.add_argument("--timeout", type=positive_int, default=60, help="seconds allowed per candidate")
    args = parser.parse_args(argv)
    if (args.levels_from == "table4") != (args.task in ("countdown", "sokoban")):
        parser.error("--levels-from table4 is for countdown/sokoban; rg or ladder for the RG curriculum tasks")
    n_levels = len(level_configs(args.task, args.levels_from))
    try:
        levels = [int(s) for s in args.levels.split(",")] if args.levels is not None else list(range(1, n_levels + 1))
    except ValueError:
        parser.error("--levels must be comma-separated integers")
    if not levels or len(set(levels)) != len(levels) or any(not 1 <= n <= n_levels for n in levels):
        parser.error(f"--levels must be distinct integers in 1..{n_levels}")
    if args.n is not None and args.n < len(levels):
        parser.error("--n must allow at least one row per selected level")
    counts = ([args.n // len(levels) + (i >= len(levels) - args.n % len(levels)) for i in range(len(levels))]
              if args.n is not None else [args.per_level] * len(levels))
    if max(counts) > args.max_attempts:
        parser.error("--max-attempts must be at least the requested count per level")
    if args.out.resolve() in {path.resolve() for path in args.exclude}:
        parser.error("--out cannot overwrite an --exclude file")
    rows = generate(args.task, levels, counts, args.seed, args.exclude, args.max_attempts, args.timeout,
                    args.levels_from)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
