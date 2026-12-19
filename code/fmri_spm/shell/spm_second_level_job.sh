#!/bin/bash
#SBATCH --job-name=spm_l2_mod
#SBATCH --output=spm_l2_mod_%j.log
#SBATCH --error=spm_l2_mod_%j.err
#SBATCH --partition=partition_1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --exclude=node1

set -u

echo "================================================================"
echo "SPM second-level modulation job"
echo "Start: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-NA}"
echo "Host: $(hostname)"
echo "Workdir: $(pwd)"
echo "================================================================"

# ============================================================================
# Configuration
# ============================================================================
# MODE:
#   all         -> per-run group analysis + cross-text mean analysis
#   by_run      -> only per-run group analysis
#   across_texts-> only cross-text mean analysis
#   across_texts_subject_contrast -> within-subject combined first-level contrast, then group one-sample t-test
#   conjunction -> conjunction across existing run-wise second-level maps
#   conjunction_viz -> render PNG summaries from an existing conjunction directory
MODE="${MODE:-conjunction}"

MATLAB_BIN="${MATLAB_BIN:-matlab}"
SPM_DIR="${SPM_DIR:-REPLACE_ME_DATA_ROOT/software/spm}"
MATLAB_EXTRA_ARGS="${MATLAB_EXTRA_ARGS:-}"
# FIRST_LEVEL_ROOT="${FIRST_LEVEL_ROOT:-REPLACE_ME_DATA_ROOT/fmri/glm_results_spm8_dwell_smooth/GLM}"
# SECOND_LEVEL_ROOT="${SECOND_LEVEL_ROOT:-REPLACE_ME_DATA_ROOT/fmri/glm_results_spm8_dwell_smooth/L2}"

FIRST_LEVEL_ROOT="${FIRST_LEVEL_ROOT:-REPLACE_ME_DATA_ROOT/fmri/glm_prp_probability_final_main/GLM}"
SECOND_LEVEL_ROOT="${SECOND_LEVEL_ROOT:-REPLACE_ME_DATA_ROOT/fmri/glm_prp_probability_final_main/L2}"
TASK_NAME="${TASK_NAME:-read}"
RUN_INDICES="${RUN_INDICES:-1:5}"
# Exact first-level pmod contrast to collect. For multi-modulation models,
# run separate jobs with MODULATION_NAME=modulation, modulation2, modulation3, ...
MODULATION_NAME="${MODULATION_NAME:-modulation}"
MODULATION_NAME_LIST="${MODULATION_NAME_LIST:-modulation}"
MODULATION_LABEL_MAP="${MODULATION_LABEL_MAP:-modulation=l2score}"
# MODULATION_NAME_LIST="${MODULATION_NAME_LIST:-modulation modulation2 modulation3 modulation4 modulation5}"
# MODULATION_LABEL_MAP="${MODULATION_LABEL_MAP:-modulation=l2score;modulation2=Count_Regress_Out;modulation3=Skip_Count;modulation4=TRIAL_DWELL_TIME;modulation5=TRIAL_FIXATION_COUNT}"
# MODULATION_LABEL_MAP="${MODULATION_LABEL_MAP:-modulation=l2score;modulation2=TRIAL_FIXATION_COUNT;modulation3=TRIAL_DWELL_TIME;modulation4=Skip_Count;modulation5=Count_Regress_Out}"

export MODULATION_LABEL_MAP
CONJ_P_UNC="${CONJ_P_UNC:-0.001}"
CONJ_CONTRAST_NUMBER="${CONJ_CONTRAST_NUMBER:-1}"
CONJ_DIRECTION="${CONJ_DIRECTION:-positive}"
CONJ_MIN_RUNS="${CONJ_MIN_RUNS:-5}"
CONJ_DIR="${CONJ_DIR:-}"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATLAB_SCRIPT_DIR="REPLACE_ME_PROJECT_ROOT/fmri/scripts/"

echo "Configuration:"
echo "  MODE=$MODE"
echo "  MATLAB_BIN=$MATLAB_BIN"
echo "  MATLAB_EXTRA_ARGS=$MATLAB_EXTRA_ARGS"
echo "  SPM_DIR=$SPM_DIR"
echo "  FIRST_LEVEL_ROOT=$FIRST_LEVEL_ROOT"
echo "  SECOND_LEVEL_ROOT=$SECOND_LEVEL_ROOT"
echo "  TASK_NAME=$TASK_NAME"
echo "  RUN_INDICES=$RUN_INDICES"
echo "  MODULATION_NAME=$MODULATION_NAME"
echo "  MODULATION_NAME_LIST=$MODULATION_NAME_LIST"
echo "  MODULATION_LABEL_MAP=$MODULATION_LABEL_MAP"
echo "  CONJ_P_UNC=$CONJ_P_UNC"
echo "  CONJ_CONTRAST_NUMBER=$CONJ_CONTRAST_NUMBER"
echo "  CONJ_DIRECTION=$CONJ_DIRECTION"
echo "  CONJ_MIN_RUNS=$CONJ_MIN_RUNS"
echo "  CONJ_DIR=$CONJ_DIR"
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

if [ ! -d "$FIRST_LEVEL_ROOT" ]; then
    echo "First-level root not found: $FIRST_LEVEL_ROOT"
    exit 1
fi

if [ ! -d "$MATLAB_SCRIPT_DIR" ]; then
    echo "MATLAB script directory not found: $MATLAB_SCRIPT_DIR"
    exit 1
fi

mkdir -p "$SECOND_LEVEL_ROOT"

format_p_token() {
    local p_value="$1"
    local sanitized="${p_value//./p}"
    echo "p${sanitized}"
}

# ============================================================================
# Build MATLAB command
# ============================================================================
case "$MODE" in
    all)
        MATLAB_FUNC="run_spm_second_level_all"
        ;;
    by_run)
        MATLAB_FUNC="run_spm_second_level_by_run"
        ;;
    across_texts)
        MATLAB_FUNC="run_spm_second_level_across_texts"
        ;;
    across_texts_subject_contrast)
        MATLAB_FUNC="run_spm_second_level_across_texts_subject_contrast"
        ;;
    conjunction)
        MATLAB_FUNC="run_spm_second_level_conjunction"
        ;;
    conjunction_viz)
        MATLAB_FUNC="visualize_spm_conjunction"
        ;;
    *)
        echo "Unsupported MODE: $MODE"
        echo "Use one of: all, by_run, across_texts, across_texts_subject_contrast, conjunction, conjunction_viz"
        exit 1
        ;;
esac

LOG_DIR="$SECOND_LEVEL_ROOT/logs"
mkdir -p "$LOG_DIR"

EXIT_CODE=0

for CURRENT_MODULATION_NAME in $MODULATION_NAME_LIST; do
    MATLAB_LOG="$LOG_DIR/${MODE}_${CURRENT_MODULATION_NAME}_$(date +%Y%m%d_%H%M%S)_job${SLURM_JOB_ID:-manual}.log"

    echo ""
    echo "----------------------------------------------------------------"
    echo "Running MATLAB function: $MATLAB_FUNC"
    echo "Current modulation: $CURRENT_MODULATION_NAME"
    echo "MATLAB log: $MATLAB_LOG"
    echo "----------------------------------------------------------------"

    if [ "$MODE" = "conjunction" ]; then
        MATLAB_CMD="addpath(genpath('$SPM_DIR')); addpath('$MATLAB_SCRIPT_DIR'); \
        try, $MATLAB_FUNC('$SECOND_LEVEL_ROOT', '$TASK_NAME', $RUN_INDICES, '$CURRENT_MODULATION_NAME', $CONJ_P_UNC, $CONJ_CONTRAST_NUMBER, '$CONJ_DIRECTION', $CONJ_MIN_RUNS); \
        catch ME, fprintf('Error: %s\\n', ME.message); disp(ME.stack); exit(1); end;"
    elif [ "$MODE" = "conjunction_viz" ]; then
        CURRENT_CONJ_DIR="$CONJ_DIR"
        if [ -z "$CURRENT_CONJ_DIR" ]; then
            CONJ_P_TOKEN="$(format_p_token "$CONJ_P_UNC")"
            CURRENT_CONJ_DIR="$SECOND_LEVEL_ROOT/${TASK_NAME}_${CURRENT_MODULATION_NAME}_conjunction_${CONJ_DIRECTION}_${CONJ_P_TOKEN}_min${CONJ_MIN_RUNS}"
        fi
        MATLAB_CMD="addpath(genpath('$SPM_DIR')); addpath('$MATLAB_SCRIPT_DIR'); \
        try, $MATLAB_FUNC('$CURRENT_CONJ_DIR'); \
        catch ME, fprintf('Error: %s\\n', ME.message); disp(ME.stack); exit(1); end;"
    else
        MATLAB_CMD="addpath(genpath('$SPM_DIR')); addpath('$MATLAB_SCRIPT_DIR'); \
        try, $MATLAB_FUNC('$FIRST_LEVEL_ROOT', '$SECOND_LEVEL_ROOT', '$TASK_NAME', $RUN_INDICES, '$CURRENT_MODULATION_NAME', '$SPM_DIR'); \
        catch ME, fprintf('Error: %s\\n', ME.message); disp(ME.stack); exit(1); end;"
    fi

    "$MATLAB_BIN" $MATLAB_EXTRA_ARGS -nodisplay -nosplash -nodesktop -r "$MATLAB_CMD; exit;" 2>&1 | tee "$MATLAB_LOG"

    CURRENT_EXIT_CODE=${PIPESTATUS[0]}
    if [ $CURRENT_EXIT_CODE -ne 0 ]; then
        echo "Failed for modulation: $CURRENT_MODULATION_NAME"
        EXIT_CODE=$CURRENT_EXIT_CODE
        break
    fi
done

echo ""
echo "Second-level job finished"
echo "End: $(date)"
echo "Exit code: $EXIT_CODE"
echo "================================================================"

exit $EXIT_CODE
