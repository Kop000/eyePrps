#!/bin/bash
#SBATCH --job-name=l2_gsrt_bilstm
#SBATCH --output=l2_gsrt_bilstm_%j.log
#SBATCH --error=l2_gsrt_bilstm_%j.err
#SBATCH --partition=partition_1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=100:00:00

set -euo pipefail

echo "Node and Environment Info:"
echo "Running on node: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local}"
echo "SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID:-all}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Date: $(date)"

source activate eyetracking
export WANDB_MODE=offline

if [[ -f "./src/experiment.py" ]]; then
  PROJECT_DIR="$PWD"
  EXPERIMENT_PY="./src/experiment.py"
elif [[ -f "./dyslexia-seqmod-master/src/experiment.py" ]]; then
  PROJECT_DIR="$PWD/dyslexia-seqmod-master"
  EXPERIMENT_PY="./dyslexia-seqmod-master/src/experiment.py"
else
  echo "Cannot find src/experiment.py from $PWD" >&2
  exit 1
fi

echo "PROJECT_DIR: $PROJECT_DIR"
echo "EXPERIMENT_PY: $EXPERIMENT_PY"
echo "Launch directory is kept as: $PWD"

# GSRT median-split binary task using the selected BiLSTM setting.
# The target is built from one GSRT score per subject:
# GSRT < cohort median -> 0; GSRT >= cohort median -> 1.
# Feature-level and text-level SHAP remain enabled:
# Text 1 = Mars; Text 2 = Supertanker; Text 3 = Math;
# Text 4 = Global Positioning System; Text 5 = Electric Circuit.
#
# Format: task_name|experiment.py arguments
TASKS=(
  "gsrt_median_bilstm_5fold5seed_expanded_auc|--model sentence_sequence_lstm --l2-target label_gsrt_median --wordvectors none --num-folds 5 --feature-preset sentence --summary-tag gsrt_median_bilstm_5fold5seed_expanded_auc --cv-repeats 5 --cv-seeds 42,43,44,45,46 --max-epochs 50 --sequence-lstm-tune --sequence-lstm-grid expanded --sequence-lstm-objective auc --sequence-lstm-threshold fixed --sequence-lstm-bidirectional --sequence-lstm-checkpoint-metric val_loss --sequence-lstm-legacy-rng --shap --shap-max-samples 256 --noattention --no-hidden-state --no-wandb"
)

run_task() {
  local task="$1"
  local name="${task%%|*}"
  local args="${task#*|}"

  export LOG_BASENAME="$name"
  export RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

  echo "============================================================"
  echo "TASK_NAME: $name"
  echo "TASK_ARGS: $args"
  echo "RUN_TIMESTAMP: $RUN_TIMESTAMP"
  echo "============================================================"

  # Intentionally allow shell word splitting for the argument list above.
  python "$EXPERIMENT_PY" $args
}

if [[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]+$ ]]; then
  task_index="$SLURM_ARRAY_TASK_ID"
  if (( task_index < 0 || task_index >= ${#TASKS[@]} )); then
    echo "SLURM_ARRAY_TASK_ID=$task_index is out of range 0..$((${#TASKS[@]} - 1))" >&2
    exit 1
  fi
  run_task "${TASKS[$task_index]}"
else
  for task in "${TASKS[@]}"; do
    run_task "$task"
  done
fi
