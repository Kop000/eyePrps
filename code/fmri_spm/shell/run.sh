#!/bin/bash
#SBATCH --job-name=assert       # 作业名称
#SBATCH --output=assert%j.log   # 输出日志文件名称（%j 代表作业ID）
#SBATCH --error=assert%j.err     # 错误日志文件名称
#SBATCH --partition=partition_1      # 使用实际可用的分区名称
#SBATCH --ntasks=1                   # 总任务数
#SBATCH --cpus-per-task=3          # 每个任务分配的CPU核心数
#SBATCH --mem=5G                    # 每个任务分配的内存大小
#SBATCH --time=100:00:00              # 运行时间限制（HH:MM:SS）
echo "🔍 Node and Environment Info:"
echo "Running on node: $(hostname)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"
# resolvectl
# [REDACTED: internal login command removed for public release]

source activate eyetracking
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# PY_DIR="$(cd "$SCRIPT_DIR/../python" && pwd)"
# conda clean --all
# conda install -c conda-forge nilearn
# conda install numpy scipy scikit-learn matplotlib pandas pillow -y
# pip cache purge
# pip install --timeout 60 -i https://pypi.tuna.tsinghua.edu.cn/simple nilearn 

# 创建必要的fMRI分析目录结构

echo "🔧 创建fMRI分析目录结构..."

# 基础目录
BASE_DIR="REPLACE_ME_PROJECT_ROOT/fmri"

# 需要创建的目录列表
directories=(
    "$BASE_DIR/ds003974-download"
    "$BASE_DIR/preprocessed_test/fmriprep"
    "$BASE_DIR/glm_results"
    "$BASE_DIR/glm_viz"
    "$BASE_DIR/group_analysis"
    "$BASE_DIR/processed_events"
    "$BASE_DIR/l2_scores"
)

# 创建目录
# for dir in "${directories[@]}"; do
#     if [ ! -d "$dir" ]; then
#         echo "创建目录: $dir"
#         mkdir -p "$dir"
#     else
#         echo "目录已存在: $dir"
#     fi
# done

# echo "✅ 目录结构创建完成"
# echo ""
# echo "📁 目录结构:"
# echo "   - 原始数据: $BASE_DIR/ds003974-download"
# echo "   - 预处理: $BASE_DIR/preprocessed_test/fmriprep"
# echo "   - GLM结果: $BASE_DIR/glm_results"
# echo "   - 可视化: $BASE_DIR/glm_viz"
# echo "   - 组分析: $BASE_DIR/group_analysis"
# echo "   - 处理事件: $BASE_DIR/processed_events"
# echo "   - L2分数: $BASE_DIR/l2_scores"
# python "./scripts/assert.py" \
#   --lstm_file REPLACE_ME_PROJECT_ROOT/eyetracking/all_cv_sentence_predictions_lstm_none_20260316_083622.xlsx \
#   --events_dir REPLACE_ME_PROJECT_ROOT/fmri/ds003988 \
#   --output_dir REPLACE_ME_PROJECT_ROOT/fmri/processed_events6_dwell \
#   --l2_scores_dir REPLACE_ME_PROJECT_ROOT/fmri/l2_scores6_dwell \
#   --eye_file REPLACE_ME_PROJECT_ROOT/eyetracking/data/cleaned/eyetracking_cleaned_run_0.csv \
#   --mod_version dwell

# python "./scripts/assert.py" \
#   --lstm_file REPLACE_ME_PROJECT_ROOT/eyetracking/data/results/experiment_20260518_164720/predictions/all_cv_sentence_predictions_lstm_none_20260518_171105.xlsx \
#   --events_dir REPLACE_ME_PROJECT_ROOT/fmri/ds003988 \
#   --output_dir REPLACE_ME_PROJECT_ROOT/fmri/processed_events8_dwell \
#   --l2_scores_dir REPLACE_ME_PROJECT_ROOT/fmri/l2_scores8 \
#   --eye_file REPLACE_ME_PROJECT_ROOT/eyetracking/data/cleaned/eyetracking_cleaned_run_0.csv \
#   --mod_version none
python "./scripts/assert.py" \
  --lstm_file REPLACE_ME_PROJECT_ROOT/fmri/score/all_cv_sentence_predictions_lstm_none_final_prp_mean_legacy_columns.xlsx \
  --events_dir REPLACE_ME_PROJECT_ROOT/fmri/ds003988 \
  --output_dir REPLACE_ME_PROJECT_ROOT/fmri/processed_events_final_main_prp_probability \
  --l2_scores_dir REPLACE_ME_PROJECT_ROOT/fmri/l2_scores_final_main_prp_probability \
  --eye_file REPLACE_ME_PROJECT_ROOT/eyetracking/data/cleaned/eyetracking_cleaned_run_0.csv \
  --mod_version none
# python "./scripts/qc_spm_contrasts.py" \
#   --root REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_dwell \
#   --out  REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_dwell/qc \
#   --p 0.001
# python "./scripts/qc_spm_contrasts.py" \
#   --root REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_iaffd \
#   --out  REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_iaffd/qc \
#   --p 0.001
# python "$PY_DIR/glm.py" --subj 01 --tr 0.4
# python "$PY_DIR/visu.py" --subj 04
# python "$PY_DIR/group.py" \
#   --zmap_dir REPLACE_ME_PROJECT_ROOT/fmri/glm_results \
#   --output_dir REPLACE_ME_PROJECT_ROOT/fmri/group_analysis \
#   --n_subj 56
