# data

Task datasets used by the trainers and evals in this repo. The trainers support **sorting**, **LCM**, **preorder traversal**, Countdown/Sokoban, and the **Reasoning Gym curriculum tasks** (countdown, dice, lcm, string manipulation). `multiplication/` holds data for a retired task (no trainer support).

```
data/
  sorting/
    sorting_1000.jsonl               train, all lengths     (config "all")
    sorting_1000_L8-128.jsonl        train, lengths 8, 128  (config "L8-128")
    sorting_1000_L8-16-128.jsonl     train, lengths 8, 16, 128
    sorting_1000_L8-16-32-128.jsonl  train, lengths 8, 16, 32, 128
    sorting_1000_step8.jsonl         train, lengths 8, 16, 24, ..., 128
    sorting_1000_L64.jsonl           train, length 64 only (reward-hint GRPO)
    sorting_val_100.jsonl            validation, all lengths
    sorting_calib_1600_step8_seed2.jsonl  calibration, lengths 8, 16, 24, ..., 128 (seed 2)
    sorting_calib_160_step8_seed2.jsonl   small calibration, same lengths, 10 each (seed 2)
  multiplication/
    multiplication_1000.jsonl              train, all digit counts
    multiplication_1000_L2-10.jsonl        train, digits 2, 10
    multiplication_1000_L2-4-10.jsonl      train, digits 2, 4, 10
    multiplication_1000_L2-4-6-10.jsonl    train, digits 2, 4, 6, 10
    multiplication_val_100.jsonl           validation, all digit counts
  lcm/
    lcm_1000.jsonl                   train, all digit counts         (all pairs)
    lcm_1000_L2-32.jsonl             train, digits 2, 32
    lcm_1000_L2-4-32.jsonl           train, digits 2, 4, 32
    lcm_1000_L2-4-8-32.jsonl         train, digits 2, 4, 8, 32
    lcm_val_100.jsonl                validation, all digit counts
    lcm_wo_coprime_*.jsonl           same five files, only pairs with GCD > 1
    lcm_wo_coprime_val_1600_step2.jsonl  validation, digits 2, 4, ..., 32 (150-step sweep)
    lcm_wo_coprime_1000_L32.jsonl        train, digits 32 only (150-step sweep)
    lcm_wo_coprime_calib_1600_step2_seed2.jsonl  calibration, digits 2, 4, ..., 32 (seed 2)
    lcm_wo_coprime_val_1500_step2.jsonl  earlier 4-digit-start val, unused
    lcm_wo_coprime_1000_L4-*.jsonl       earlier 4-digit-start train configs, unused
  lcm_wo_coprime/                    copies of data/lcm/lcm_wo_coprime_*.jsonl for --task lcm_wo_coprime
    lcm_wo_coprime_1000.jsonl        (identical files; tests/test_lcm.py checks they match)
    lcm_wo_coprime_1000_L2-32.jsonl
    lcm_wo_coprime_1000_L2-4-32.jsonl
    lcm_wo_coprime_1000_L2-4-8-32.jsonl
    lcm_wo_coprime_val_100.jsonl
    lcm_wo_coprime_val_1500_step2.jsonl, lcm_wo_coprime_1000_L32.jsonl, lcm_wo_coprime_1000_L4-*.jsonl
    lcm_wo_coprime_val_1600_step2.jsonl, lcm_wo_coprime_calib_1600_step2_seed2.jsonl
  preorder/
    preorder_1000.jsonl              train, all node counts
    preorder_1000_L8-128.jsonl       train, nodes 8, 128
    preorder_1000_L8-16-128.jsonl    train, nodes 8, 16, 128
    preorder_1000_L8-16-32-128.jsonl train, nodes 8, 16, 32, 128
    preorder_val_100.jsonl           validation, all node counts
    preorder_val_1600_step8.jsonl    validation, nodes 8, 16, 24, ..., 128 (150-step sweep)
    preorder_1000_L128.jsonl         train, nodes 128 only (150-step sweep)
    preorder_calib_1600_step8_seed2.jsonl  calibration, nodes 8, 16, 24, ..., 128 (seed 2)
```

The `*_calib_*_seed2.jsonl` files mirror each task's 150-step-sweep val set (16 levels x 100) with seed 2 (val uses seed 1, train seed 0) and share no problem with any val or train file.

## Sorting task

**Task.** Given an unsorted list of integers, output the list in ascending order.

**Record format.** Each file is JSON Lines, with one problem per line:

```json
{"list": [2201, 9325, 1033, 4179, 1931, 8117, 7364, 7737], "sorted": [1033, 1931, 2201, 4179, 7364, 7737, 8117, 9325]}
```

| field | type | meaning |
| --- | --- | --- |
| `list` | `list[int]` | the problem: integers drawn uniformly from [0, 10000]; duplicates are allowed; never already sorted |
| `sorted` | `list[int]` | the reference answer, `sorted(list)` |

Trainers read only `list`: `sgs.common.load_targets` loads it with `load_dataset("json", ...)`. The gold answer is recomputed as `sorted(list)`, so `sorted` is a redundant sanity field.

**Difficulty = list length.** Lengths are 8, 16, 32, 64, 128. Base Qwen3-4B gets val pass@5 of 0.9 / 0.8 at lengths 8 / 16 and 0.0 at 32, 64 and 128, so the long lists are the hard targets that self-play is meant to unlock. Results are reported per length as pass@5 (`len_8` … `len_128`, plus `all`).

**Prompt.** This is the user message, with no system prompt; the model's chat template is applied by verl or vLLM. It comes from `sgs/common.py` and is identical to `misc/sort_benchmark.py`:

```
Sort the numbers in the list in ascending order.

List: [2201, 9325, 1033, 4179, 1931, 8117, 7364, 7737]

Return only the sorted list on a single line, enclosed in \boxed{}, e.g. \boxed{[1, 2, 3]}.
```

**Verifier** (`sgs.common.parse_sorted`). The parser takes the numbers inside the first `\boxed{...}`. If there is none, it falls back to the last `[...]` in the response. The response is correct (reward 1) only if the parsed numbers exactly equal `sorted(list)`: same values, same order, same length. Otherwise the reward is 0, and an unparsable response also gets 0.

### Files

| file | rows | lengths (rows each) | used as |
| --- | --- | --- | --- |
| `sorting_1000.jsonl` | 1000 | 8, 16, 32, 64, 128 (200) | train config `all` (array task 3) |
| `sorting_1000_L8-128.jsonl` | 1000 | 8, 128 (500) | train config `L8-128` (task 0) |
| `sorting_1000_L8-16-128.jsonl` | 1000 | 8, 16 (333), 128 (334) | train config `L8-16-128` (task 1) |
| `sorting_1000_L8-16-32-128.jsonl` | 1000 | 8, 16, 32, 128 (250) | train config `L8-16-32-128` (task 2) |
| `sorting_1000_step8.jsonl` | 1000 | 8, 16, ..., 64 (63), 72, 80, ..., 128 (62) | finer-length train set (step 8) |
| `sorting_1000_L64.jsonl` | 1000 | 64 (1000) | prefix-reward GRPO, L64 |
| `sorting_val_100.jsonl` | 100 | 8, 16, 32, 64, 128 (20) | held-out validation for every run |

The `sorting_1500*.jsonl` and `sorting_2000*.jsonl` files repeat these four
training configurations with 1,500 and 2,000 total examples. Generate each
with `misc/gen_sort_data.py --seed 0 --n <size> --lengths <lengths> --out <path>`.
Counts are balanced across lengths; the 2,000-example three-length config has
666/667/667 rows at lengths 8/16/128. These are fresh generator outputs;
training-file overlap is allowed, and validation remains `sorting_val_100.jsonl`.
Run the five-epoch Qwen3-4B GRPO experiments and dependent evaluation/plots with
`bash files/scripts/sgs/run_grpo_scaled_sorting_qwen3_4b.sh`.
At batch size 32 (drop last), these use 46/62 steps per epoch, or 230/310 total.

- Rows are grouped by length in ascending order. Row order carries no meaning.
- No validation list appears in any train file.
- The train subsets leave out some lengths (e.g. 32 and 64). Validation always covers every length, so it also measures generalization to lengths that were not trained on.
- The SGS Conjecturer proposes its own synthetic lists during training. Those are not stored here; each run writes them to `<run dir>/synthetic.jsonl`.

### Regenerating

`misc/gen_sort_data.py` is deterministic given its seed. These commands reproduce the files byte for byte:

```bash
python misc/gen_sort_data.py --out data/sorting/sorting_1000.jsonl
python misc/gen_sort_data.py --n 1000 --lengths 8,128        --out data/sorting/sorting_1000_L8-128.jsonl
python misc/gen_sort_data.py --n 1000 --lengths 8,16,128     --out data/sorting/sorting_1000_L8-16-128.jsonl
python misc/gen_sort_data.py --n 1000 --lengths 8,16,32,128  --out data/sorting/sorting_1000_L8-16-32-128.jsonl
# descending order so the remainder (+1) lands on the lowest lengths
python misc/gen_sort_data.py --n 1000 --lengths 128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8 --out data/sorting/sorting_1000_step8.jsonl
python misc/gen_sort_data.py --n 1000 --lengths 64          --out data/sorting/sorting_1000_L64.jsonl
python misc/gen_sort_data.py --per-length 20 --seed 1        --out data/sorting/sorting_val_100.jsonl
python misc/gen_sort_data.py --per-length 100 --seed 1 --lengths 8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128 \
  --out data/sorting/sorting_val_1600_step8.jsonl
python misc/gen_sort_data.py --per-length 100 --seed 2 --lengths 8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128 \
  --out data/sorting/sorting_calib_1600_step8_seed2.jsonl
python misc/gen_sort_data.py --per-length 10 --seed 2 --lengths 8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128 \
  --out data/sorting/sorting_calib_160_step8_seed2.jsonl
```

- `--lengths` sets the list lengths.
- `--per-length` sets the number of rows per length. Alternatively, `--n` sets a total that is split evenly across lengths, with the remainder going to the longest.
- `--lo` / `--hi` set the integer range (default 0 / 10000).
- `--seed` defaults to 0.

### Adding a new split

1. Generate it with `misc/gen_sort_data.py` into `data/sorting/`, keeping the `{"list", "sorted"}` schema.
2. To train on it, pass `--dataset data/sorting/<file>` to any `python -m sgs.<trainer>`. For slurm, add it to the `CONFIGS`/`FILES` arrays in the `slurm_scripts/train/*.sbatch` scripts.
3. To evaluate on it, pass `DATASETS="<split>=data/sorting/<file>"` to `slurm_scripts/eval/eval_sort.sbatch`.

## Multiplication task

**Task.** Multiply two non-negative integers.

**Record format.** One problem per line: `{"number1": 4821, "number2": 7350, "product": 35434350}`. Both operands have the same digit count with no leading zeros, and `product == number1 * number2`.

**Difficulty = operand digit count.** Digit counts are 2, 4, 6, 8, 10.

### Files

| file | rows | digits (rows each) |
| --- | --- | --- |
| `multiplication_1000.jsonl` | 1000 | 2, 4, 6, 8, 10 (200) |
| `multiplication_1000_L2-10.jsonl` | 1000 | 2, 10 (500) |
| `multiplication_1000_L2-4-10.jsonl` | 1000 | 2, 4 (333), 10 (334) |
| `multiplication_1000_L2-4-6-10.jsonl` | 1000 | 2, 4, 6, 10 (250) |
| `multiplication_val_100.jsonl` | 100 | 2, 4, 6, 8, 10 (20) |

- No val pair appears in any train file, and pairs are unique within a file. Pairs are compared unordered, so `(a, b)` and `(b, a)` count as the same pair. This matters at 2 digits, where only 8100 ordered pairs exist.

### Regenerating

```bash
V=data/multiplication/multiplication_val_100.jsonl
python misc/gen_multiplication_data.py --per-length 20 --seed 1 --lengths 2,4,6,8,10 --out $V
python misc/gen_multiplication_data.py --n 1000 --lengths 2,4,6,8,10 --exclude $V --out data/multiplication/multiplication_1000.jsonl
python misc/gen_multiplication_data.py --n 1000 --lengths 2,10       --exclude $V --out data/multiplication/multiplication_1000_L2-10.jsonl
python misc/gen_multiplication_data.py --n 1000 --lengths 2,4,10     --exclude $V --out data/multiplication/multiplication_1000_L2-4-10.jsonl
python misc/gen_multiplication_data.py --n 1000 --lengths 2,4,6,10   --exclude $V --out data/multiplication/multiplication_1000_L2-4-6-10.jsonl
```

`--exclude` skips pairs that appear in the given JSONL.

## LCM task

**Task.** Compute the least common multiple of two positive integers.

**Record format.** `{"number1": 12, "number2": 18, "lcm": 36}`. Both operands have the same digit count with no leading zeros, and `lcm == math.lcm(number1, number2)`.

**Difficulty = operand digit count.** Digit counts are 2, 4, 8, 16, 32. These are the levels of the Qwen3-8B difficulty run (`files/results/qwen3_8b_difficulty/lcm.no-thinking.log`: pass@5 99 / 18 / 0 / 0 / 0), capped at 32.

**Two variants.** `lcm_*` uses uniform random pairs, and about 60% of them are coprime (GCD 1). For those pairs the LCM is just the product, so the task reduces to multiplication. `lcm_wo_coprime_*` resamples coprime pairs (`--exclude-coprime`), so every pair has GCD > 1. Each variant has its own val split. `lcm_*` trains with `--task lcm` on `data/lcm/`. `lcm_wo_coprime_*` trains with `--task lcm_wo_coprime` on `data/lcm_wo_coprime/`; that task inherits everything from `lcm` (prompts, loader, verifier, levels).

| file | rows | digits (rows each) |
| --- | --- | --- |
| `lcm_1000.jsonl` | 1000 | 2, 4, 8, 16, 32 (200) |
| `lcm_1000_L2-32.jsonl` | 1000 | 2, 32 (500) |
| `lcm_1000_L2-4-32.jsonl` | 1000 | 2, 4 (333), 32 (334) |
| `lcm_1000_L2-4-8-32.jsonl` | 1000 | 2, 4, 8, 32 (250) |
| `lcm_val_100.jsonl` | 100 | 2, 4, 8, 16, 32 (20) |

The `lcm_wo_coprime_*` files have the same layout. No val pair appears in the matching train files, and pairs are unique (unordered) within a file.

```bash
for pre in lcm lcm_wo_coprime; do
  X=""; [[ $pre == lcm_wo_coprime ]] && X=--exclude-coprime
  V=data/lcm/${pre}_val_100.jsonl
  python misc/gen_lcm_data.py $X --per-length 20 --seed 1 --lengths 2,4,8,16,32 --out $V
  python misc/gen_lcm_data.py $X --n 1000 --lengths 2,4,8,16,32 --exclude $V --out data/lcm/${pre}_1000.jsonl
  python misc/gen_lcm_data.py $X --n 1000 --lengths 2,32        --exclude $V --out data/lcm/${pre}_1000_L2-32.jsonl
  python misc/gen_lcm_data.py $X --n 1000 --lengths 2,4,32      --exclude $V --out data/lcm/${pre}_1000_L2-4-32.jsonl
  python misc/gen_lcm_data.py $X --n 1000 --lengths 2,4,8,32    --exclude $V --out data/lcm/${pre}_1000_L2-4-8-32.jsonl
done
```

**150-step sweep (wo_coprime only).** `lcm_wo_coprime_val_1600_step2.jsonl` has digits 2, 4, ..., 32 (100 each) and shares no pair with any `lcm_wo_coprime_1000*` file. The sweep trains on five configs: `L32` (1000 at 32 digits), `L2-32` (500 each), `L2-4-32` (333/333/334), `L2-4-8-32` (250 each) and `L2-4-8-16-32` (= `lcm_wo_coprime_1000.jsonl`, 200 each). All are also copied to `data/lcm_wo_coprime/`. `lcm_wo_coprime_val_1500_step2.jsonl` and `lcm_wo_coprime_1000_L4-*.jsonl` (digits from 4) are an earlier sweep, unused. Run the commands in this order:

```bash
O=data/lcm/lcm_wo_coprime_val_1600_step2.jsonl
python misc/gen_lcm_data.py --exclude-coprime --per-length 100 --seed 1 \
  --lengths 2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32 \
  --exclude data/lcm/lcm_wo_coprime_1000{,_L2-32,_L2-4-32,_L2-4-8-32}.jsonl --out $O
python misc/gen_lcm_data.py --exclude-coprime --n 1000 --lengths 32 --exclude $O \
  --out data/lcm/lcm_wo_coprime_1000_L32.jsonl
V=data/lcm/lcm_wo_coprime_val_1500_step2.jsonl
python misc/gen_lcm_data.py --exclude-coprime --per-length 100 --seed 1 \
  --lengths 4,6,8,10,12,14,16,18,20,22,24,26,28,30,32 \
  --exclude data/lcm/lcm_wo_coprime_1000{,_L2-32,_L2-4-32,_L2-4-8-32,_L32}.jsonl --out $V
for c in 4-32 4-8-32 4-8-16-32 4-8-16-24-32; do
  python misc/gen_lcm_data.py --exclude-coprime --n 1000 --lengths ${c//-/,} --exclude $V \
    --out data/lcm/lcm_wo_coprime_1000_L$c.jsonl
done
cp $O $V data/lcm/lcm_wo_coprime_1000_L{32,4-32,4-8-32,4-8-16-32,4-8-16-24-32}.jsonl data/lcm_wo_coprime/
C=data/lcm/lcm_wo_coprime_calib_1600_step2_seed2.jsonl
python misc/gen_lcm_data.py --exclude-coprime --per-length 100 --seed 2 \
  --lengths 2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32 \
  --exclude $O data/lcm/lcm_wo_coprime_1000{,_L2-32,_L2-4-32,_L2-4-8-32,_L32}.jsonl --out $C
cp $C data/lcm_wo_coprime/
```

**Training.** Use `--task lcm` (class `LCM` in `sgs/tasks.py`). The Solver prompt comes verbatim from `misc/lcm_benchmark.py`, and the answer parser is identical to its `parse_lcm`. The gold answer is recomputed from the operands and stored as a string. With slurm, `TASK_NAME=lcm` selects the all-pairs files. For the wo_coprime variant, pass `DATASET=... VAL_DATASET=...` to `files/scripts/sgs/{grpo,sgs_onpolicy_grpo}_lcm_qwen3_4b.sbatch`.

## Preorder traversal task

**Task.** Given the inorder and postorder traversals of a binary tree with unique labels, output its preorder traversal.

**Record format.** `{"inorder": [0, 3, 2, 1], "postorder": [3, 0, 1, 2], "preorder": [2, 0, 3, 1]}`. Labels are `0 … n-1` and shuffled. Each subtree has a random left-subtree size.

**Difficulty = node count.** Node counts are 8, 16, 32, 64, 128. Qwen3-8B without thinking gets pass@5 of 19 / 0 / 0 / 0 / 0.

| file | rows | nodes (rows each) |
| --- | --- | --- |
| `preorder_1000.jsonl` | 1000 | 8, 16, 32, 64, 128 (200) |
| `preorder_1000_L8-128.jsonl` | 1000 | 8, 128 (500) |
| `preorder_1000_L8-16-128.jsonl` | 1000 | 8, 16 (333), 128 (334) |
| `preorder_1000_L8-16-32-128.jsonl` | 1000 | 8, 16, 32, 128 (250) |
| `preorder_val_100.jsonl` | 100 | 8, 16, 32, 64, 128 (20) |

No val tree appears in any train file (checked by `tests/test_preorder.py`).

**Fine-grained split (150-step sweep).** `preorder_val_1600_step8.jsonl` has nodes 8, 16, ..., 128 (100 each). `preorder_1000_L128.jsonl` is the hardest-only train set (1000 at 128 nodes). The sweep trains on five configs: `L128`, `L8-128`, `L8-16-128`, `L8-16-32-128` and `L8-16-32-64-128` (= `preorder_1000.jsonl`); none shares a tree with the val set.

```bash
G=misc/gen_preordertraversal_data.py
python $G --per-length 20 --seed 1 --out data/preorder/preorder_val_100.jsonl
python $G --out data/preorder/preorder_1000.jsonl
python $G --n 1000 --lengths 8,128       --out data/preorder/preorder_1000_L8-128.jsonl
python $G --n 1000 --lengths 8,16,128    --out data/preorder/preorder_1000_L8-16-128.jsonl
python $G --n 1000 --lengths 8,16,32,128 --out data/preorder/preorder_1000_L8-16-32-128.jsonl
python $G --per-length 100 --seed 1 --lengths 8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128 \
  --out data/preorder/preorder_val_1600_step8.jsonl
python $G --n 1000 --lengths 128 --out data/preorder/preorder_1000_L128.jsonl
python $G --per-length 100 --seed 2 --lengths 8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128 \
  --out data/preorder/preorder_calib_1600_step8_seed2.jsonl
```

**Training.** Use `--task preorder` (class `Preorder` in `sgs/tasks.py`). A problem is `[inorder, postorder]`. The gold preorder is recomputed by `preorder_from`, which also rejects Conjecturer problems whose two traversals don't come from one tree. The Solver prompt and parser come verbatim from `misc/preorder_benchmark.py`. With slurm, use `TASK_NAME=preorder`.

## Reasoning Gym curriculum tasks

**Tasks** (`--task`, classes in `sgs/tasks.py`): `rg_countdown`, `dice`, `rg_lcm` (LCM of a list, RG's `lcm`; not the two-operand `lcm` above), `string_manipulation`. Every row is generated by Reasoning Gym and kept only if our verifier accepts RG's answer, which stays in the row as `solution` (never shown to the Solver).

**Levels.** Val and train use RG's own curriculum levels 0–3, with each range pinned to its top (`misc.rg_levels.rg_levels`), stored as `level` 1–4. Calibration rows store the 1-based cell of the task's `ladder` in `sgs/tasks.py`.

| task | val/train levels 1 / 2 / 3 / 4 | calibration ladder |
| --- | --- | --- |
| `rg_countdown` | exactly 6 / 9 / 12 / 15 numbers; values ≤ 100 / 200 / 300 / 300; target 100–500 / 1000 / 5000 / 10000 | 13 cells: 3, 4, …, 15 numbers, value/target caps of the covering RG level |
| `dice` | 4d20 / 6d25 / 8d30 / 10d35 (largest die exactly that size) | 9 cells: 2–10 dice; largest d20 (2–4), d25 (5–6), d30 (7–8), d35 (9–10) |
| `rg_lcm` | exactly 2 / 3 / 4 / 5 numbers in [100, 10³ / 10⁴ / 10⁵ / 10⁵] | 20 cells: 2–5 numbers × 2–6 digits each |
| `string_manipulation` | exactly 5 / 10 / 15 / 20 rules, string length 50 / 100 / 500 / 500 | 20 cells: n rules and a string of 25n characters, n = 1…20 |

**Formats.**
- `rg_countdown`: `{"numbers", "target", "level"}`
- `dice`: `{"dice": [sides, ...], "threshold", "level"}`
- `rg_lcm`: `{"numbers", "level"}`
- `string_manipulation`: `{"rules": [RG rule sentences], "string", "level"}`

| file | rows | used as |
| --- | --- | --- |
| `<task>/<task>_val_200.jsonl` | 50 per level 1–4 (seed 1) | validation; level 4 = hardest subset |
| `<task>/<task>_1000_L4.jsonl` | 1000 at level 4 (seed 0) | hard-only train set |
| `<task>/<task>_calib_<n>_ladder_seed2.jsonl` | 10 per ladder cell (seed 2) | SSP calibration (`--calib-dataset`) |

No problem appears in more than one file (`tests/test_rg_ladder.py` checks this). Regenerate with:

```bash
for t in rg_countdown dice rg_lcm string_manipulation; do
  d=data/$t; case $t in rg_countdown) nc=130;; dice) nc=90;; *) nc=200;; esac
  V=$d/${t}_val_200.jsonl; T=$d/${t}_1000_L4.jsonl
  python -m misc.gen_rg_data --task $t --levels-from rg --per-level 50 --seed 1 --out $V
  python -m misc.gen_rg_data --task $t --levels-from rg --levels 4 --n 1000 --seed 0 --exclude $V --out $T
  python -m misc.gen_rg_data --task $t --levels-from ladder --per-level 10 --seed 2 --exclude $V $T \
    --out $d/${t}_calib_${nc}_ladder_seed2.jsonl
done
```

## Tests

`tests/test_<task>.py` (sorting, lcm, preorder; `test_rg_ladder.py` for the RG curriculum tasks) trace each task's pipeline offline: data files, then Solver prompt, then output parsing and verifying, then Conjecturer prompt and parsing, then Guide prompt and scores, then the verl parquet and `compute_score`. Run one with `$PYTHON tests/test_lcm.py`.
