#!/bin/bash
#SBATCH --job-name=sgs-onpolicy-grpo-mv-calib
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=1-12:00:00
#SBATCH --mem=400G
#SBATCH --output=files/logs/%x-%j.out

# On-policy SGS-GRPO with calibration-weighted majority vote (sgs.sgs_onpolicy_grpo_mv_calib):
# synthetic problems get the plurality-vote reward, with the GRPO advantage scaled by the
# Solver's MV accuracy on the closest calibration level (re-measured every CALIB_EVERY
# Solver steps). Sorting L128, percentile R_solve. Otherwise as sgs_onpolicy_grpo_mv.sbatch.
#
# Usage (from the repo root):
#   sbatch -A <account> -p <partition> slurm_scripts/train/sgs_onpolicy_grpo_mv_calib.sbatch
# Env overrides: CALIB_EVERY (5) CALIB_DATASET MODEL NUM_ITERS (5) MINI_BATCH_SIZE (32) K (8) RESP_LEN (4096) OUT_ROOT (files/runs)
# Extra CLI flags pass through to sgs.sgs_onpolicy_grpo_mv_calib.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f env.sh ]] && source env.sh   # optional, user-provided (modules, HF_HOME, PYTHON, OUT_ROOT)
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAY_DEDUP_LOGS=0
# Ray session dir on node-local /tmp: long shared-filesystem paths push Ray's unix
# sockets past the 107-byte AF_UNIX limit.
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-local}"
mkdir -p "${RAY_TMPDIR}"

CALIB_EVERY="${CALIB_EVERY:-5}"
CALIB_DATASET="${CALIB_DATASET:-data/sorting/sorting_calib_160_step8_seed2.jsonl}"
MODEL="${MODEL:-Qwen/Qwen3-4B}"
NUM_ITERS="${NUM_ITERS:-5}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-32}"
K="${K:-8}"
RESP_LEN="${RESP_LEN:-4096}"
DATASET="data/sorting/sorting_1000_L128.jsonl"
VAL_DATASET="data/sorting/sorting_val_100.jsonl"
OUT_ROOT="${OUT_ROOT:-files/runs}"
M="${MODEL##*/}"
RUN_NAME="sgs-onpolicy-grpo-mv-calib${CALIB_EVERY}-${M,,}-sorting-L128-${NUM_ITERS}iters-mbs${MINI_BATCH_SIZE}-k${K}-optim-reset"
# -j<job> suffix lets eval jobs find this run from TRAIN_JOB=<job>.
OUT_DIR="${OUT_ROOT}/${RUN_NAME}-$(date +%Y%m%d-%H%M%S)-j${SLURM_JOB_ID:-local}"
mkdir -p "${OUT_DIR}"
echo "host: $(hostname)  run: ${RUN_NAME}  out: ${OUT_DIR}  data: ${DATASET}  calib: ${CALIB_DATASET}"
nvidia-smi -L

"${PYTHON}" -m sgs.sgs_onpolicy_grpo_mv_calib \
    --calib-dataset "${CALIB_DATASET}" \
    --calib-every "${CALIB_EVERY}" \
    --r-solve percentile \
    --dataset "${DATASET}" \
    --val-dataset "${VAL_DATASET}" \
    --model "${MODEL}" \
    --out-dir "${OUT_DIR}" \
    --run-name "${RUN_NAME}" \
    --n-gpus 4 \
    --iters "${NUM_ITERS}" \
    --mini-batch-size "${MINI_BATCH_SIZE}" \
    --k "${K}" \
    --solver-response-length "${RESP_LEN}" \
    --conj-response-length "${RESP_LEN}" \
    --guide-response-length "${RESP_LEN}" \
    --reset-optimizer \
    "$@"
