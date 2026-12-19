#!/bin/bash
#SBATCH --job-name=spm_conj345
#SBATCH --output=spm_conj345_%j.log
#SBATCH --error=spm_conj345_%j.err
#SBATCH --partition=partition_1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --exclude=node1

set -u

echo "================================================================"
echo "SPM conjunction batch job (minRuns = 3, 4, 5)"
echo "Start: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-NA}"
echo "Host: $(hostname)"
echo "Workdir: $(pwd)"
echo "================================================================"

# ============================================================================
# Configuration
# ============================================================================
MATLAB_BIN="${MATLAB_BIN:-matlab}"
SPM_DIR="${SPM_DIR:-REPLACE_ME_DATA_ROOT/software/spm}"
SECOND_LEVEL_ROOT="${SECOND_LEVEL_ROOT:-REPLACE_ME_DATA_ROOT/fmri/glm_results_spm8_dwell_smooth4mm/L2}"
TASK_NAME="${TASK_NAME:-read}"
RUN_INDICES="${RUN_INDICES:-1:5}"
MODULATION_NAME="${MODULATION_NAME:-modulation}"
MODULATION_NAME_LIST="${MODULATION_NAME_LIST:-modulation}"
MODULATION_LABEL_MAP="${MODULATION_LABEL_MAP:-modulation=l2score}"

# MODULATION_NAME_LIST="${MODULATION_NAME_LIST:-modulation modulation2 modulation3 modulation4 modulation5}"
# MODULATION_LABEL_MAP="${MODULATION_LABEL_MAP:-modulation=l2score;modulation2=Count_Regress_Out;modulation3=Skip_Count;modulation4=TRIAL_DWELL_TIME;modulation5=TRIAL_FIXATION_COUNT}"
# MODULATION_LABEL_MAP="${MODULATION_LABEL_MAP:-modulation=l2score;modulation2=TRIAL_FIXATION_COUNT;modulation3=TRIAL_DWELL_TIME;modulation4=Skip_Count;modulation5=Count_Regress_Out}"

export MODULATION_LABEL_MAP
CONJ_P_UNC="${CONJ_P_UNC:-}"
CONJ_P_UNC_LIST="${CONJ_P_UNC_LIST:-${CONJ_P_UNC:-0.01 0.05 0.001 0.005}}"
CONJ_CONTRAST_NUMBER="${CONJ_CONTRAST_NUMBER:-1}"
CONJ_DIRECTION="${CONJ_DIRECTION:-positive}"
MIN_RUNS_LIST="${MIN_RUNS_LIST:-3 4 5}"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATLAB_SCRIPT_DIR="REPLACE_ME_PROJECT_ROOT/fmri/scripts"

echo "Configuration:"
echo "  MATLAB_BIN=$MATLAB_BIN"
echo "  SPM_DIR=$SPM_DIR"
echo "  SECOND_LEVEL_ROOT=$SECOND_LEVEL_ROOT"
echo "  TASK_NAME=$TASK_NAME"
echo "  RUN_INDICES=$RUN_INDICES"
echo "  MODULATION_NAME=$MODULATION_NAME"
echo "  MODULATION_NAME_LIST=$MODULATION_NAME_LIST"
echo "  MODULATION_LABEL_MAP=$MODULATION_LABEL_MAP"
echo "  CONJ_P_UNC=$CONJ_P_UNC"
echo "  CONJ_P_UNC_LIST=$CONJ_P_UNC_LIST"
echo "  CONJ_CONTRAST_NUMBER=$CONJ_CONTRAST_NUMBER"
echo "  CONJ_DIRECTION=$CONJ_DIRECTION"
echo "  MIN_RUNS_LIST=$MIN_RUNS_LIST"
echo "  MATLAB_SCRIPT_DIR=$MATLAB_SCRIPT_DIR"

# ============================================================================
# Environment checks
# ============================================================================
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

if [ ! -d "$SECOND_LEVEL_ROOT" ]; then
    echo "Second-level root not found: $SECOND_LEVEL_ROOT"
    exit 1
fi

if [ ! -d "$MATLAB_SCRIPT_DIR" ]; then
    echo "MATLAB script directory not found: $MATLAB_SCRIPT_DIR"
    exit 1
fi

LOG_DIR="$SECOND_LEVEL_ROOT/logs"
mkdir -p "$LOG_DIR"

run_matlab() {
    local matlab_cmd="$1"
    local matlab_log="$2"

    "$MATLAB_BIN" -nodisplay -nosplash -nodesktop -r "$matlab_cmd" 2>&1 | tee "$matlab_log"
    return ${PIPESTATUS[0]}
}

format_p_token() {
    local p_value="$1"
    local sanitized="${p_value//./p}"
    echo "p${sanitized}"
}

for CURRENT_MODULATION_NAME in $MODULATION_NAME_LIST; do
    for CONJ_P_UNC_CURRENT in $CONJ_P_UNC_LIST; do
        CONJ_P_TOKEN="$(format_p_token "$CONJ_P_UNC_CURRENT")"
        for MIN_RUNS in $MIN_RUNS_LIST; do
            echo ""
            echo "----------------------------------------------------------------"
            echo "Running conjunction for modulation=$CURRENT_MODULATION_NAME pUnc=$CONJ_P_UNC_CURRENT minRuns=$MIN_RUNS"
            echo "----------------------------------------------------------------"

            CONJ_LOG="$LOG_DIR/conjunction_${CURRENT_MODULATION_NAME}_${CONJ_P_TOKEN}_min${MIN_RUNS}_$(date +%Y%m%d_%H%M%S)_job${SLURM_JOB_ID:-manual}.log"
            CONJ_CMD="addpath(genpath('$SPM_DIR')); addpath('$MATLAB_SCRIPT_DIR'); \
            try, run_spm_second_level_conjunction('$SECOND_LEVEL_ROOT', '$TASK_NAME', $RUN_INDICES, '$CURRENT_MODULATION_NAME', $CONJ_P_UNC_CURRENT, $CONJ_CONTRAST_NUMBER, '$CONJ_DIRECTION', $MIN_RUNS); \
            catch ME, fprintf('Error: %s\\n', ME.message); disp(ME.stack); exit(1); end; \
            exit;"

            run_matlab "$CONJ_CMD" "$CONJ_LOG"
            EXIT_CODE=$?
            if [ $EXIT_CODE -ne 0 ]; then
                echo "Conjunction failed for modulation=$CURRENT_MODULATION_NAME pUnc=$CONJ_P_UNC_CURRENT minRuns=$MIN_RUNS"
                exit $EXIT_CODE
            fi

            CONJ_DIR="$SECOND_LEVEL_ROOT/${TASK_NAME}_${CURRENT_MODULATION_NAME}_conjunction_${CONJ_DIRECTION}_${CONJ_P_TOKEN}_min${MIN_RUNS}"
            VIZ_LOG="$LOG_DIR/conjunction_viz_${CURRENT_MODULATION_NAME}_${CONJ_P_TOKEN}_min${MIN_RUNS}_$(date +%Y%m%d_%H%M%S)_job${SLURM_JOB_ID:-manual}.log"
            VIZ_CMD="addpath(genpath('$SPM_DIR')); addpath('$MATLAB_SCRIPT_DIR'); \
            try, visualize_spm_conjunction('$CONJ_DIR'); \
            catch ME, fprintf('Error: %s\\n', ME.message); disp(ME.stack); exit(1); end; \
            exit;"

            run_matlab "$VIZ_CMD" "$VIZ_LOG"
            EXIT_CODE=$?
            if [ $EXIT_CODE -ne 0 ]; then
                echo "Visualization failed for modulation=$CURRENT_MODULATION_NAME pUnc=$CONJ_P_UNC_CURRENT minRuns=$MIN_RUNS"
                exit $EXIT_CODE
            fi
        done
    done
done

echo ""
echo "All conjunction runs finished"
echo "End: $(date)"
echo "================================================================"
