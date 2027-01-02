#!/bin/bash
#SBATCH --job-name=grpo-steps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --time=2-00:00:00
#SBATCH --mem=400G
#SBATCH --array=0-4
#SBATCH --output=files/logs/%x-%A_%a.out

# GRPO (sgs.solver_simple) for exactly STEPS Solver steps (32 prompts x 8), step-matched against
# sgs_onpolicy_grpo_prefilter_steps.sbatch. Every EVAL_EVERY steps: train pass@1 (n=1) and
# fine-grained val pass@1/5/8 (n=8). One array task per train config (see slurm_scripts/README.md).
#
# Usage (from the repo root):
#   sbatch -A <account> -p <partition> --export=ALL,TASK_NAME=preorder slurm_scripts/train/grpo_steps.sbatch
# Env overrides: TASK_NAME (lcm_wo_coprime | preorder | countdown | sokoban), STEPS (150),
#   EVAL_EVERY (10), EVAL_N (1), VAL_EVAL_N (8), TRAIN_SEED (0), OUT_ROOT (files/runs),
#   TRAIN_DATASET, VAL_DATASET, CONFIG_LABEL

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f env.sh ]] && source env.sh   # optional, user-provided (modules, HF_HOME, PYTHON, OUT_ROOT)
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAY_DEDUP_LOGS=0
# Ray session dir on node-local /tmp: long shared-filesystem paths push Ray's unix
# sockets past the 107-byte AF_UNIX limit.
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-local}"
mkdir -p "${RAY_TMPDIR}"

TASK_NAME="${TASK_NAME:?TASK_NAME is required (lcm_wo_coprime | preorder | countdown | sokoban)}"
case "${TASK_NAME}" in
    lcm_wo_coprime)
        CONFIGS=(L32 L2-32 L2-4-32 L2-4-8-32 L2-4-8-16-32)
        FILES=(lcm_wo_coprime_1000_L32 lcm_wo_coprime_1000_L2-32 lcm_wo_coprime_1000_L2-4-32
               lcm_wo_coprime_1000_L2-4-8-32 lcm_wo_coprime_1000)
        VAL=lcm_wo_coprime_val_1600_step2 ;;
    preorder)
        CONFIGS=(L128 L8-128 L8-16-128 L8-16-32-128 L8-16-32-64-128)
        FILES=(preorder_1000_L128 preorder_1000_L8-128 preorder_1000_L8-16-128
               preorder_1000_L8-16-32-128 preorder_1000)
        VAL=preorder_val_1600_step8 ;;
    countdown)
        CONFIGS=(L10 L1-10 L1-3-10 L1-3-5-10 L1-3-5-7-10)
        FILES=(countdown_1000_L10 countdown_1000_L1-10 countdown_1000_L1-3-10
               countdown_1000_L1-3-5-10 countdown_1000_L1-3-5-7-10)
        VAL=countdown_val_1000 ;;
    sokoban)
        CONFIGS=(L7 L1-7 L1-2-7 L1-2-4-7 L1-2-4-6-7)
        FILES=(sokoban_1000_L7 sokoban_1000_L1-7 sokoban_1000_L1-2-7
               sokoban_1000_L1-2-4-7 sokoban_1000_L1-2-4-6-7)
        VAL=sokoban_val_700 ;;
    *) echo "unknown TASK_NAME=${TASK_NAME}" >&2; exit 1 ;;
esac
TASK="${SLURM_ARRAY_TASK_ID:-0}"

STEPS="${STEPS:-150}"
EVAL_EVERY="${EVAL_EVERY:-10}"
DATASET="${TRAIN_DATASET:-data/${TASK_NAME}/${FILES[$TASK]}.jsonl}"
VAL_DATASET="${VAL_DATASET:-data/${TASK_NAME}/${VAL}.jsonl}"
CONFIG_LABEL="${CONFIG_LABEL:-${CONFIGS[$TASK]}}"
# verl stops at trainer.total_training_steps; enough epochs to reach it (drop_last batches)
STEPS_PER_EPOCH=$(( $(wc -l < "${DATASET}") / 32 ))
EPOCHS=$(( (STEPS + STEPS_PER_EPOCH - 1) / STEPS_PER_EPOCH ))
OUT_ROOT="${OUT_ROOT:-files/runs}"
RUN_NAME="grpo-qwen3-4b-${TASK_NAME}-${CONFIG_LABEL}-${STEPS}steps-bs32-mbs32-k8-resp4096"
# -j<array job>_<task> suffix lets eval jobs find this run from TRAIN_JOB=<array job>_<task>.
OUT_DIR="${OUT_ROOT}/${RUN_NAME}-$(date +%Y%m%d-%H%M%S)-j${SLURM_ARRAY_JOB_ID:-local}_${TASK}"
mkdir -p "${OUT_DIR}"
echo "host: $(hostname)  run: ${RUN_NAME}  out: ${OUT_DIR}  data: ${DATASET}  val: ${VAL_DATASET}"
echo "steps=${STEPS} (epochs=${EPOCHS} x ${STEPS_PER_EPOCH}) eval_every=${EVAL_EVERY}"
nvidia-smi -L

"${PYTHON}" -m sgs.solver_simple \
    --task "${TASK_NAME}" --dataset "${DATASET}" --val-dataset "${VAL_DATASET}" \
    --model Qwen/Qwen3-4B --out-dir "${OUT_DIR}" --run-name "${RUN_NAME}" \
    --n-gpus 2 --adv-estimator grpo --epochs "${EPOCHS}" \
    --train-batch-size 32 --mini-batch-size 32 --k 8 --response-length 4096 \
    --seed "${TRAIN_SEED:-0}" --eval-every "${EVAL_EVERY}" --save-every 0 \
    --val-eval-n "${VAL_EVAL_N:-8}" data.val_batch_size=400 \
    actor_rollout_ref.rollout.val_kwargs.n="${EVAL_N:-1}" \
    trainer.total_training_steps="${STEPS}"
