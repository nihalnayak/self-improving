#!/bin/bash
#SBATCH --job-name=sgs-simple-steps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=2-00:00:00
#SBATCH --mem=400G
#SBATCH --output=files/logs/%x-%j.out

# Original SGS Simple, capped by Solver optimizer steps for comparison with GRPO.
# Env overrides: STEPS (300), EVAL_EVERY (10), TRAIN_SEED (0), TRAIN_DATASET,
#   VAL_DATASET, OUT_ROOT (files/runs), VAL_EVAL_N (8)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f env.sh ]] && source env.sh
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAY_DEDUP_LOGS=0
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-local}"
mkdir -p "${RAY_TMPDIR}"

STEPS="${STEPS:-300}"
EVAL_EVERY="${EVAL_EVERY:-10}"
TRAIN_DATASET="${TRAIN_DATASET:-data/countdown/countdown_1000_L15.jsonl}"
VAL_DATASET="${VAL_DATASET:-data/countdown/countdown_val_1000_L15.jsonl}"
OUT_ROOT="${OUT_ROOT:-files/runs}"
RUN_NAME="sgs-simple-qwen3-4b-countdown-L15-${STEPS}steps-mbs256-k8-resp4096"
OUT_DIR="${OUT_ROOT}/${RUN_NAME}-$(date +%Y%m%d-%H%M%S)-j${SLURM_JOB_ID:-local}"
mkdir -p "${OUT_DIR}"
echo "host: $(hostname) run: ${RUN_NAME} out: ${OUT_DIR} data: ${TRAIN_DATASET} val: ${VAL_DATASET}"
nvidia-smi -L

"${PYTHON}" -m sgs.sgs_simple \
    --task countdown --dataset "${TRAIN_DATASET}" --val-dataset "${VAL_DATASET}" \
    --model Qwen/Qwen3-4B --out-dir "${OUT_DIR}" --run-name "${RUN_NAME}" \
    --n-gpus 4 --iters 1000 --max-solver-steps "${STEPS}" \
    --eval-every 0 --eval-every-steps "${EVAL_EVERY}" --eval-n 1 \
    --val-eval-n "${VAL_EVAL_N:-8}" --save-every 0 \
    --mini-batch-size 256 --k 8 \
    --solver-response-length 4096 --conj-response-length 4096 --guide-response-length 4096 \
    --seed "${TRAIN_SEED:-0}"
