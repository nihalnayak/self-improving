#!/bin/bash
#SBATCH --job-name=plot-steps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=0-00:30:00
#SBATCH --mem=16G
#SBATCH --output=files/logs/%x-%j.out

# Plots + CSVs of the 150-step sweep (visualize.sort_steps_match_150) from the eval_steps.sbatch
# results: val pass@1 over Solver steps, and final val pass@1/5/8 per level. CPU only.
#
# Usage (from the repo root; see slurm_scripts/README.md):
#   sbatch -p <cpu partition> --export=ALL,TASK_NAME=preorder,RESULTS=<dir>,VAL_DATASET=<val.jsonl> \
#       slurm_scripts/visualize/steps_match.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f env.sh ]] && source env.sh   # optional, user-provided (modules, HF_HOME, PYTHON, OUT_ROOT)
PYTHON="${PYTHON:-python}"
"${PYTHON}" -m visualize.sort_steps_match_150 --task "${TASK_NAME:?}" \
    --results-dir "${RESULTS:?}" --validation "${VAL_DATASET:?}"
