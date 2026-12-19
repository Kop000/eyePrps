#!/bin/bash
#SBATCH --job-name=glm
#SBATCH --output=spm_glm_%A_%a.log
#SBATCH --error=spm_glm_%A_%a.err
#SBATCH --partition=partition_1
#SBATCH --array=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --exclude=node1
echo "================================================================"
echo "🚀 SPM 一阶GLM (sub-$SLURM_ARRAY_TASK_ID)"
echo "📅 Start: $(date)"
echo "SBATCH_JOB_ID: $SLURM_JOB_ID"
echo "================================================================"

# ============================================================================
# 配置
# ============================================================================
SUBJ_ID=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
FMRIPREP_DIR="REPLACE_ME_PROJECT_ROOT/fmri/preprocessed/"
EVENTS_DIR="REPLACE_ME_PROJECT_ROOT/fmri/processed_events/"
OUTPUT_DIR="REPLACE_ME_DATA_ROOT/fmri/glm_results_spm/"
TR=0.4
N_RUNS=5

# MATLAB/SPM路径（根据您的环境修改）
MATLAB_BIN="matlab"  # 或使用 module load matlab
SPM_DIR="REPLACE_ME_DATA_ROOT/software/spm"  # SPM12安装目录

# ============================================================================
# 环境检查
# ============================================================================
echo ""
echo "🔍 环境检查..."

# 检查MATLAB
if [ -x "$MATLAB_BIN" ]; then
    echo "   ✅ MATLAB: $MATLAB_BIN"
else
    echo "   ❌ MATLAB不存在: $MATLAB_BIN"
    echo "   尝试使用 module load matlab"
    module load matlab 2>/dev/null || { echo "❌ 无法加载MATLAB"; exit 1; }
    MATLAB_BIN=$(which matlab)
    echo "   ✅ MATLAB: $MATLAB_BIN"
fi

# 检查SPM
if [ -d "$SPM_DIR" ]; then
    echo "   ✅ SPM: $SPM_DIR"
else
    echo "   ❌ SPM不存在: $SPM_DIR"
    exit 1
fi

# 创建输出目录
mkdir -p $OUTPUT_DIR/sub-${SUBJ_ID}

# ============================================================================
# 运行SPM GLM
# ============================================================================
echo ""
echo "⚙️  运行SPM一阶GLM..."

# 方法1: 使用MATLAB命令行（推荐）
# 将 MATLAB 命令拆成数组，避免反斜杠换行可能带来的空格/转义问题
$MATLAB_BIN -nodisplay -nosplash -nodesktop -r \
    "cd REPLACE_ME_PROJECT_ROOT/fmri; \
     addpath('$SPM_DIR'); \
     addpath('REPLACE_ME_PROJECT_ROOT/fmri/scripts/matlab'); \
     try, run_spm_glm('$SUBJ_ID', '$FMRIPREP_DIR', '$OUTPUT_DIR', $TR); \
     catch ME, fprintf('错误: %s\\n', ME.message); exit(1); end; \
     exit;" 2>&1 | tee $OUTPUT_DIR/sub-${SUBJ_ID}/matlab_log.txt

EXIT_CODE=${PIPESTATUS[0]}

# 执行并实时记录日志
"${MATLAB_CMD[@]}" 2>&1 | tee "$OUTPUT_DIR/sub-${SUBJ_ID}/matlab_log.txt"
EXIT_CODE=${PIPESTATUS[0]}
