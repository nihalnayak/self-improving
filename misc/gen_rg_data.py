# I decided to comment this out because I have added gen_countdown_data and gen_sokoban_data, which are more modern and checked more thoroughly.

# """Generate unique, solution-checked countdown or Sokoban JSONL for SGS.

# One invocation writes one dataset. Rows match Countdown.load / Sokoban.load,
# with an additional `solution` field retained for auditing (not shown to the Solver).
# Levels are the 1-based anchors shared with misc.rg_levels_benchmark.

# From the repository root, after `source env.sh`:
#     "$PYTHON" -m misc.gen_rg_data --task countdown --per-level 100 --seed 1 \
#         --out data/countdown/countdown_val_1000.jsonl
#     "$PYTHON" -m misc.gen_rg_data --task countdown --levels 1,3,5,7,10 --n 1000 \
#         --exclude data/countdown/countdown_val_1000.jsonl \
#         --out data/countdown/countdown_1000_L1-3-5-7-10.jsonl
#     "$PYTHON" -m misc.gen_rg_data --task sokoban --per-level 100 --seed 1 \
#         --out data/sokoban/sokoban_val_700.jsonl
#     "$PYTHON" -m misc.gen_rg_data --task sokoban --levels 7 --n 1000 \
#         --exclude data/sokoban/sokoban_val_700.jsonl \
#         --out data/sokoban/sokoban_1000_L7.jsonl

# Different seeds alone do not ensure disjoint puzzles; use --exclude for every
# training file. Sokoban generation searches for solutions and can be slow.
# Reproducibility assumes the same candidates complete within the timeout.
# """

# import argparse
# import json
# import random
# import signal
# from contextlib import contextmanager
# from pathlib import Path

# from misc.rg_levels import LEVELS
# from sgs.tasks import TASKS


# def problem_key(task, p):
#     """Puzzle identity excludes the reference solution, level label and input order."""
#     if task == "countdown":
#         return tuple(sorted(p["numbers"])), p["target"]
#     return tuple("".join(row.split()) for row in p["board"])


# @contextmanager
# def generation_timeout(seconds):
#     """Bound RG's internal Sokoban retry loop as well as its solution search."""
#     def expired(signum, frame):
#         raise TimeoutError("Puzzle generation timed out")

#     previous = signal.signal(signal.SIGALRM, expired)
#     signal.setitimer(signal.ITIMER_REAL, seconds)
#     try:
#         yield
#     finally:
#         signal.setitimer(signal.ITIMER_REAL, 0)
#         signal.signal(signal.SIGALRM, previous)


# def generate(task, levels, counts, seed=0, exclude=(), max_attempts=10000, timeout=60):
#     """Build all rows before writing anything; fail if any level cannot be filled."""
#     from reasoning_gym.factory import create_dataset

#     adapter = TASKS[task]
#     seen = {problem_key(task, p) for path in exclude for p in adapter.load(path)}
#     rows = []
#     for level, count in zip(levels, counts):
#         level_seed = random.Random(f"{seed}:{task}:{level}").getrandbits(64)
#         dataset = create_dataset(task, **LEVELS[task][level - 1], seed=level_seed, size=max_attempts)
#         accepted, timed_out = 0, 0
#         for index in range(max_attempts):
#             try:
#                 with generation_timeout(timeout):
#                     entry = dataset[index]
#             except TimeoutError:
#                 timed_out += 1
#                 continue
#             except ValueError:
#                 # Countdown can exhaust its internal candidate-generation attempts.
#                 continue
#             if task == "countdown":
#                 p = {"numbers": sorted(entry["metadata"]["numbers"]),
#                      "target": entry["metadata"]["target"], "level": level}
#             else:
#                 board = ["".join(line.split()) for line in entry["metadata"]["gamestr"].strip().splitlines()]
#                 p = {"board": board, "level": level}
#             key = problem_key(task, p)
#             solution = entry["answer"]
#             if key in seen or not adapter.verify("\\boxed{" + solution + "}", p):
#                 continue
#             # Skip initially solved Sokoban puzzles, even if a nonempty witness is supplied.
#             if task == "sokoban" and not any("@" in row for row in p["board"]):
#                 continue
#             seen.add(key)
#             rows.append({**p, "solution": solution})
#             accepted += 1
#             if accepted % 100 == 0 or accepted == count:
#                 print(f"{task} L{level}: {accepted}/{count} puzzles, {index + 1} attempts, {timed_out} timeouts", flush=True)
#             if accepted == count:
#                 break
#         if accepted != count:
#             raise RuntimeError(f"{task} L{level}: generated {accepted}/{count} unique valid puzzles "
#                                f"after {max_attempts} attempts ({timed_out} timed out)")
#     return rows


# def positive_int(value):
#     number = int(value)
#     if number <= 0:
#         raise argparse.ArgumentTypeError("must be a positive integer")
#     return number


# def main(argv=None):
#     parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
#     parser.add_argument("--task", choices=("countdown", "sokoban"), required=True)
#     parser.add_argument("--levels", help="comma-separated anchor levels; default: all levels")
#     parser.add_argument("--n", type=positive_int, help="total rows balanced across levels; overrides --per-level")
#     parser.add_argument("--per-level", type=positive_int, default=100)
#     parser.add_argument("--seed", type=int, default=0)
#     parser.add_argument("--exclude", type=Path, nargs="+", default=[], help="JSONL files of puzzles to exclude")
#     parser.add_argument("--out", type=Path, required=True)
#     parser.add_argument("--max-attempts", type=positive_int, default=10000, help="candidate limit per level")
#     parser.add_argument("--timeout", type=positive_int, default=60, help="seconds allowed per candidate")
#     args = parser.parse_args(argv)
#     try:
#         levels = [int(s) for s in args.levels.split(",")] if args.levels is not None else list(range(1, len(LEVELS[args.task]) + 1))
#     except ValueError:
#         parser.error("--levels must be comma-separated integers")
#     if not levels or len(set(levels)) != len(levels) or any(not 1 <= n <= len(LEVELS[args.task]) for n in levels):
#         parser.error(f"--levels must be distinct integers in 1..{len(LEVELS[args.task])}")
#     if args.n is not None and args.n < len(levels):
#         parser.error("--n must allow at least one row per selected level")
#     counts = ([args.n // len(levels) + (i >= len(levels) - args.n % len(levels)) for i in range(len(levels))]
#               if args.n is not None else [args.per_level] * len(levels))
#     if max(counts) > args.max_attempts:
#         parser.error("--max-attempts must be at least the requested count per level")
#     if args.out.resolve() in {path.resolve() for path in args.exclude}:
#         parser.error("--out cannot overwrite an --exclude file")
#     rows = generate(args.task, levels, counts, args.seed, args.exclude, args.max_attempts, args.timeout)
#     args.out.parent.mkdir(parents=True, exist_ok=True)
#     with args.out.open("w") as stream:
#         for row in rows:
#             stream.write(json.dumps(row) + "\n")
#     print(f"Wrote {len(rows)} rows to {args.out}")


# if __name__ == "__main__":
#     main()
