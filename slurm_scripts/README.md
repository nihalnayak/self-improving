# slurm_scripts

Train, evaluate and plot GRPO vs SGS (Qwen3-4B) on `lcm_wo_coprime` (LCM pairs with GCD > 1),
`preorder`, `countdown` and `sokoban`. Run every command from the repo root.

## Setup (once)

1. Build the Python env: see [Installation](../README.md#installation).
2. Create `env.sh` at the repo root (gitignored; every job sources it). Set `PYTHON` to your env:
   ```bash
   module purge
   module load gcc/15.2.0-fasrc01 cuda/13.3.1-fasrc01
   export PYTHON="${HOME}/.conda/envs/sgs/bin/python"
   export PATH="$(dirname "${PYTHON}"):${PATH}"
   export HF_HOME="/n/netscratch/dam_lab/Lab/${USER}/.cache/huggingface"
   export OUT_ROOT="${OUT_ROOT:-/n/netscratch/dam_lab/Lab/${USER}/sgs/runs}"   # runs + checkpoints
   export TOKENIZERS_PARALLELISM=false
   ```
3. Log in to wandb and create the log dir:
   ```bash
   wandb login
   mkdir -p files/logs
   ```
4. In every shell you submit from (or in `~/.bashrc`):
   ```bash
   export SBATCH_ACCOUNT=kempner_dam_lab SBATCH_PARTITION=kempner_h200
   ```
5. Check: `source env.sh && "$PYTHON" tests/test_lcm.py` should end with `N/N passed`.

## Run the 150-step sweep

GRPO vs SGS-OnPolicy-GRPO with a base-Solver pre-filter, matched at 150 Solver steps (32 prompts x 8
each) on 5 train configs (array tasks 0-4), from hardest-only to five levels. Both evaluate every 10
steps on a fine-grained val set (100 per level, 8 samples each). One eval job per run
then scores the final checkpoint at pass@1/5/8, and a CPU plot job runs after all evals succeed.

| `T` | train configs | val levels |
| --- | --- | --- |
| `lcm_wo_coprime` | `L32`, `L2-32`, `L2-4-32`, `L2-4-8-32`, `L2-4-8-16-32` (digits) | digits 2, 4, ..., 32 (16) |
| `preorder` | `L128`, `L8-128`, `L8-16-128`, `L8-16-32-128`, `L8-16-32-64-128` (nodes) | nodes 8, 16, ..., 128 (16) |
| `countdown` | `L10`, `L1-10`, `L1-3-10`, `L1-3-5-10`, `L1-3-5-7-10` | levels 1-10 (10) |
| `sokoban` | `L7`, `L1-7`, `L1-2-7`, `L1-2-4-7`, `L1-2-4-6-7` | levels 1-7 (7) |

### Countdown and sokoban data

Each training file has 1,000 distinct puzzles. Countdown validation has 100 puzzles at each of
levels 1-10 (1,000 total); sokoban has 100 at each of levels 1-7 (700 total). Anchor settings are
in `misc/rg_levels.py`; these are generation configurations, not measured difficulty scores.
Reference solutions are stored for checking and are not included in Solver prompts.

The generated files are already under `data/countdown/` and `data/sokoban/`. To regenerate
validation first, then the five training mixtures, run this block once per task. It checks
reference solutions and excludes validation puzzles by their inputs, regardless of level label.
Sokoban generation includes solution searches; use a CPU compute node for large datasets.

```bash
source env.sh
T=countdown                             # or: T=sokoban
case "$T" in
  countdown) CONFIGS=(L10 L1-10 L1-3-10 L1-3-5-10 L1-3-5-7-10); NVAL=1000 ;;
  sokoban) CONFIGS=(L7 L1-7 L1-2-7 L1-2-4-7 L1-2-4-6-7); NVAL=700 ;;
  *) echo "Unknown data task: $T" >&2; exit 1 ;;
esac
VAL=data/$T/${T}_val_${NVAL}.jsonl
"$PYTHON" -m misc.gen_rg_data --task "$T" --seed 1 --per-level 100 --out "$VAL"
for c in "${CONFIGS[@]}"; do
  levels=${c#L}; levels=${levels//-/,}
  "$PYTHON" -m misc.gen_rg_data --task "$T" --levels "$levels" --n 1000 --seed 0 \
    --exclude "$VAL" --out "data/$T/${T}_1000_$c.jsonl"
done
```

Check the task adapters with `"$PYTHON" tests/test_countdown.py` and
`"$PYTHON" tests/test_sokoban.py`; generator checks are in `tests/test_gen_rg_data.py`.
Run `"$PYTHON" tests/test_sweep_tasks.py` for CPU checks of task selection, evaluation and plots.
The new tasks use their boxed-answer prompts from `sgs/tasks.py`, so their base-model scores
are evaluated again by the sweep rather than reused from the earlier Reasoning Gym benchmark.

### Current runnable sweep

Run the block once per task:

```bash
T=sokoban                               # or: lcm_wo_coprime, countdown, sokoban
case "$T" in
  preorder)
    CONFIGS=(L128 L8-128 L8-16-128 L8-16-32-128 L8-16-32-64-128)
    VAL=data/$T/preorder_val_1600_step8.jsonl ;;
  lcm_wo_coprime)
    CONFIGS=(L32 L2-32 L2-4-32 L2-4-8-32 L2-4-8-16-32)
    VAL=data/$T/lcm_wo_coprime_val_1600_step2.jsonl ;;
  countdown)
    CONFIGS=(L10 L1-10 L1-3-10 L1-3-5-10 L1-3-5-7-10)
    VAL=data/$T/countdown_val_1000.jsonl ;;
  sokoban)
    CONFIGS=(L7 L1-7 L1-2-7 L1-2-4-7 L1-2-4-6-7)
    VAL=data/$T/sokoban_val_700.jsonl ;;
  *) echo "Unknown sweep task: $T" >&2; exit 1 ;;
esac
RESULTS=files/results/sgs/steps_match_${T}_qwen3-4b_150steps_seed0
EV="ALL,TASK_NAME=$T,RESULTS=$RESULTS,VAL_DATASET=$VAL"

G=$(sbatch --parsable --export=ALL,TASK_NAME=$T slurm_scripts/train/grpo_steps.sbatch)
S=$(sbatch --parsable --export=ALL,TASK_NAME=$T slurm_scripts/train/sgs_onpolicy_grpo_prefilter_steps.sbatch)
EVALS=$(sbatch --parsable --export=$EV,LABEL=base slurm_scripts/eval/eval_steps.sbatch)
for i in 0 1 2 3 4; do
  c=${CONFIGS[$i]}
  EVALS+=:$(sbatch --parsable --dependency=afterok:${G}_$i --kill-on-invalid-dep=yes \
    --export=$EV,LABEL=grpo-$c,TRAIN_JOB=${G}_$i slurm_scripts/eval/eval_steps.sbatch)
  EVALS+=:$(sbatch --parsable --dependency=afterok:${S}_$i --kill-on-invalid-dep=yes \
    --export=$EV,LABEL=sgs-onpolicy-grpo-prefilter-$c,TRAIN_JOB=${S}_$i slurm_scripts/eval/eval_steps.sbatch)
done
P=$(sbatch --parsable -p kempner_cpu --dependency=afterok:$EVALS --kill-on-invalid-dep=yes \
  --export=$EV slurm_scripts/visualize/steps_match.sbatch)
echo "$T: GRPO $G, SGS $S, evals $EVALS, plot $P"
```

Training takes up to 2 days. Watch it with `squeue -u $USER`; logs are in `files/logs/`.

Outputs in `$RESULTS`:
- `validation_progress_pass1.png`: overall val pass@1 vs Solver step, one panel per train config
- `validation_final_pass{1,5,8}.png`: final val pass@k per level
- `periodic_scores.csv`, `final_validation_scores.csv`

## Old run scripts (5-epoch)

The earlier protocol, kept for reference: 5-epoch GRPO vs 5-iteration SGS on 4 train configs, with
pass@5 on the old 100-row val sets. It also covers `T=lcm`.

Do the three steps once per task: `T=lcm`, `T=lcm_wo_coprime`, `T=preorder`.

### 1. Train + eval

GRPO (5 epochs) and SGS (5 iterations) on 4 train configs (array tasks 0-3). Each eval starts when
its own training task succeeds; the base-model evals start right away.

```bash
T=lcm                                    # or: T=lcm_wo_coprime, T=preorder
RESULTS=files/results/sgs/eval_${T}_qwen3-4b_5ep
if [[ $T == lcm* ]]; then CONFIGS=(L2-32 L2-4-32 L2-4-8-32 all); else CONFIGS=(L8-128 L8-16-128 L8-16-32-128 all); fi

G=$(sbatch --parsable --export=ALL,TASK_NAME=$T slurm_scripts/train/grpo.sbatch)
S=$(sbatch --parsable --export=ALL,TASK_NAME=$T slurm_scripts/train/sgs_onpolicy_grpo.sbatch)
echo "$T: GRPO array $G, SGS array $S"          # write these down: step 2 needs S

for i in 0 1 2 3; do
  c=${CONFIGS[$i]}; f=${T}_1000; [[ $c != all ]] && f+=_$c
  D="train=data/$T/$f.jsonl val=data/$T/${T}_val_100.jsonl"
  # eval each run's last checkpoint once its training task succeeds, and the base model now
  sbatch -t 4:00:00 --dependency=afterok:${G}_$i \
    --export=ALL,LABEL=grpo-$c,TRAIN_JOB=${G}_$i,RESULTS=$RESULTS,DATASETS="$D" slurm_scripts/eval/eval_sort.sbatch --task $T
  sbatch -t 4:00:00 --dependency=afterok:${S}_$i \
    --export=ALL,LABEL=sgs-onpolicy-grpo-reset-$c,TRAIN_JOB=${S}_$i,RESULTS=$RESULTS,DATASETS="$D" slurm_scripts/eval/eval_sort.sbatch --task $T
  sbatch -t 4:00:00 \
    --export=ALL,LABEL=base-$c,CKPT=Qwen/Qwen3-4B,RESULTS=$RESULTS,DATASETS="$D" slurm_scripts/eval/eval_sort.sbatch --task $T
done
```

Training takes about a day. Watch it with `squeue -u $USER`; logs are in `files/logs/`.

### 2. Synthetic difficulty (after SGS training finishes)

```bash
T=lcm                                    # or: T=lcm_wo_coprime, T=preorder
S=<SGS array job id>
ROOT=/n/netscratch/dam_lab/Lab/$USER/sgs/runs
for run in "$ROOT"/sgs-onpolicy-grpo-*-${T}-*-5iters-*-j${S}_*; do
sbatch -J synth --gres=gpu:1 --cpus-per-task=12 --mem=64G -t 4:00:00 -o files/logs/%x-%j.out <<EOF
#!/bin/bash
source env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
"\$PYTHON" -m analysis.synthetic_difficulty --task $T --run "$run" \
    --out-dir files/results/sgs/synthetic_difficulty_$T/$(basename "$run")
EOF
done
```

### 3. Plots (after the evals finish; CPU is enough)

```bash
source env.sh
T=lcm                                    # or: T=lcm_wo_coprime, T=preorder
ROOT=/n/netscratch/dam_lab/Lab/$USER/sgs/runs
R=files/results/sgs/eval_${T}_qwen3-4b_5ep
"$PYTHON" -m visualize.sort_curves --task $T --results-dir $R --runs-root $ROOT
"$PYTHON" -m visualize.sort_curves --task $T --results-dir $R --runs-root $ROOT --metric pass1
"$PYTHON" -m visualize.sort_eval   --task $T --results-dir $R
"$PYTHON" -m visualize.pass_at_k   --task $T --sort-results-dir $R --save-png
"$PYTHON" -m visualize.sgs_synth   --task $T --results-dir files/results/sgs/synthetic_difficulty_$T --runs-root $ROOT
```

Main figures:
- `files/results/sgs/eval_${T}_qwen3-4b_5ep/sort_curves_{train,val}.png`: pass@5 per epoch or
  iteration, GRPO vs SGS vs base, one row per train config
- in the same dir: `sort_eval*.png` and `pass_at_k_*.png`
- `files/results/sgs/synthetic_difficulty_${T}/sgs_synth.png`
