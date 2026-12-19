#!/bin/bash
#SBATCH --job-name=spm_cross_report
#SBATCH --output=spm_cross_report_%j.log
#SBATCH --error=spm_cross_report_%j.err
#SBATCH --partition=partition_1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --exclude=node1

set -u

echo "================================================================"
echo "SPM cross-run result report job"
echo "Start: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-NA}"
echo "Host: $(hostname)"
echo "Workdir: $(pwd)"
echo "================================================================"

MATLAB_BIN="${MATLAB_BIN:-matlab}"
SPM_DIR="${SPM_DIR:-REPLACE_ME_DATA_ROOT/software/spm}"
SECOND_LEVEL_ROOT="${SECOND_LEVEL_ROOT:-REPLACE_ME_DATA_ROOT/fmri/glm_results_spm9_multi/L2}"
TASK_NAME="${TASK_NAME:-read}"
MODULATION_NAME="${MODULATION_NAME:-modulation}"
ANALYSIS_KIND="${ANALYSIS_KIND:-across_texts_subject_contrast}"
CONTRAST_NUMBER="${CONTRAST_NUMBER:-1}"
P_UNC="${P_UNC:-0.001}"
CLUSTER_P_FWE="${CLUSTER_P_FWE:-0.05}"
ATLAS_NAME="${ATLAS_NAME:-Neuromorphometrics}"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATLAB_SCRIPT_DIR="${MATLAB_SCRIPT_DIR:-$SCRIPT_ROOT/matlab}"

SPM_RESULT_DIR="${SPM_RESULT_DIR:-$SECOND_LEVEL_ROOT/${TASK_NAME}_${MODULATION_NAME}_${ANALYSIS_KIND}}"
OUTPUT_DIR="${OUTPUT_DIR:-$SPM_RESULT_DIR/report_p001_clusterFWE05_con$(printf "%04d" "$CONTRAST_NUMBER")}"

echo "Configuration:"
echo "  MATLAB_BIN=$MATLAB_BIN"
echo "  SPM_DIR=$SPM_DIR"
echo "  MATLAB_SCRIPT_DIR=$MATLAB_SCRIPT_DIR"
echo "  SPM_RESULT_DIR=$SPM_RESULT_DIR"
echo "  OUTPUT_DIR=$OUTPUT_DIR"
echo "  CONTRAST_NUMBER=$CONTRAST_NUMBER"
echo "  P_UNC=$P_UNC"
echo "  CLUSTER_P_FWE=$CLUSTER_P_FWE"
echo "  ATLAS_NAME=$ATLAS_NAME"

if [ -x "$MATLAB_BIN" ]; then
    echo "MATLAB found: $MATLAB_BIN"
else
    echo "Trying module load matlab"
    module load matlab 2>/dev/null || { echo "Failed to load MATLAB"; exit 1; }
    MATLAB_BIN="$(which matlab)"
fi

if [ ! -d "$SPM_DIR" ]; then
    echo "SPM directory not found: $SPM_DIR"
    exit 1
fi

if [ ! -d "$SPM_RESULT_DIR" ]; then
    echo "SPM result directory not found: $SPM_RESULT_DIR"
    exit 1
fi

if [ ! -d "$MATLAB_SCRIPT_DIR" ]; then
    echo "MATLAB script directory not found: $MATLAB_SCRIPT_DIR"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
MATLAB_LOG="$LOG_DIR/cross_run_report_$(date +%Y%m%d_%H%M%S)_job${SLURM_JOB_ID:-manual}.log"

MATLAB_CMD="addpath(genpath('$SPM_DIR')); addpath('$MATLAB_SCRIPT_DIR'); \
try, export_spm_cross_run_results('$SPM_RESULT_DIR', $CONTRAST_NUMBER, $P_UNC, $CLUSTER_P_FWE, '$OUTPUT_DIR', '$ATLAS_NAME'); \
catch ME, fprintf('Error: %s\\n', ME.message); disp(ME.stack); exit(1); end; \
exit;"

"$MATLAB_BIN" -nodisplay -nosplash -nodesktop -r "$MATLAB_CMD" 2>&1 | tee "$MATLAB_LOG"
EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "Cross-run report job finished"
echo "End: $(date)"
echo "Exit code: $EXIT_CODE"
echo "================================================================"

exit $EXIT_CODE
