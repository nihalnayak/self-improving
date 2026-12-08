#!/bin/bash
#SBATCH --job-name=eval-steps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=0-04:00:00
#SBATCH --mem=128G
#SBATCH --output=files/logs/%x-%j.out

# Final val pass@1/5/8 (sgs.eval_sort, n=8) for ONE 150-step run (grpo_steps.sbatch or
# sgs_onpolicy_grpo_prefilter_steps.sbatch), or for the base model when TRAIN_JOB is unset.
# For a run, first checks that its only checkpoint is at step STEPS, then copies its periodic
# evals (args.json + eval_samples/) to ${RESULTS}/${LABEL}/periodic/ for
# slurm_scripts/visualize/steps_match.sbatch.
#
# Usage (from the repo root; see slurm_scripts/README.md):
#   sbatch ... --export=ALL,TASK_NAME=preorder,LABEL=grpo-L128,TRAIN_JOB=12345_0,RESULTS=<dir>,VAL_DATASET=<val.jsonl> \
#       slurm_scripts/eval/eval_steps.sbatch
# Required env: TASK_NAME LABEL RESULTS VAL_DATASET. Optional: TRAIN_JOB (<array job>_<task>; run dir
#   is ${OUT_ROOT}/*-j${TRAIN_JOB}) STEPS (150) OUT_ROOT (files/runs).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f env.sh ]] && source env.sh   # optional, user-provided (modules, HF_HOME, PYTHON, OUT_ROOT)
PYTHON="${PYTHON:-python}"
export TOKENIZERS_PARALLELISM=false

out="${RESULTS:?}/${LABEL:?}"
mkdir -p "${RESULTS}"
mkdir "${out}"
OUT_ROOT="${OUT_ROOT:-files/runs}"
checkpoint=Qwen/Qwen3-4B
if [[ -n "${TRAIN_JOB:-}" ]]; then
    matches=( "${OUT_ROOT}"/*-j"${TRAIN_JOB}" )
    [[ ${#matches[@]} -eq 1 && -d "${matches[0]}" ]] || { echo "Expected one run: ${matches[*]}" >&2; exit 1; }
    checkpoint="${matches[0]}"
    "${PYTHON}" - "${checkpoint}" "${LABEL}" "${STEPS:-150}" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
label = sys.argv[2]
step = int(sys.argv[3])
if label.startswith("grpo-"):
    expected = run / "ckpt" / f"global_step_{step}" / "actor" / "huggingface"
    checkpoints = list(run.glob("ckpt/global_step_*/actor/huggingface"))
else:
    row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    if row["solver/total_steps"] != step:
        raise SystemExit(f"Expected {step} Solver steps, got {row['solver/total_steps']}")
    expected = run / "ckpt" / f"iter_{row['iter']:04d}" / "solver" / "huggingface"
    checkpoints = list(run.glob("ckpt/iter_*/solver/huggingface"))
if checkpoints != [expected] or not (expected / "config.json").is_file():
    raise SystemExit(f"Expected only checkpoint {expected}, found {checkpoints}")
PY
    mkdir "${out}/periodic"
    cp -r "${checkpoint}/args.json" "${checkpoint}/eval_samples" "${out}/periodic/"
fi
echo "host: $(hostname)  label: ${LABEL}  ckpt: ${checkpoint}  out: ${out}"
nvidia-smi -L

"${PYTHON}" -m sgs.eval_sort --task "${TASK_NAME:?}" --checkpoints "${checkpoint}" --last-only \
    --datasets "val=${VAL_DATASET:?}" --n 8 --seed 0 --out-dir "${out}/final"
