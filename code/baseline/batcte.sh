#!/bin/bash
#SBATCH --job-name=sen_bstefast       # 作业名称
#SBATCH --output=sen_bstefast%j.log   # 输出日志文件名称（%j 代表作业ID）
#SBATCH --error=sen_bstefast%j.err     # 错误日志文件名称
#SBATCH --partition=partition_1      # 使用实际可用的分区名称
#SBATCH --ntasks=1                   # 总任务数
#SBATCH --cpus-per-task=6          # 每个任务分配的CPU核心数
#SBATCH --mem=10G                    # 每个任务分配的内存大小
#SBATCH --time=100:00:00              # 运行时间限制（HH:MM:SS）
#SBATCH --gres=gpu:1                    # 请求1块GPU资源

echo "🔍 Node and Environment Info:"
echo "Running on node: $(hostname)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"

# resolvectl
# [REDACTED: internal login command removed for public release]
# export HF_ENDPOINT=https://hf-mirror.com
# [REDACTED: HuggingFace login token removed for public release]

source activate eyetracking
# pip install --timeout 60 -i https://pypi.tuna.tsinghua.edu.cn/simple shap
# export WANDB_BASE_URL=https://api.bandw.top
# wandb login

export WANDB_MODE=offline
# python ./dyslexia-seqmod-master/src/newBaseline.py \
#   --dataset L2 --baseline-model all --subjpred \
#   --data-root REPLACE_ME_PROJECT_ROOT/eyetracking/data \
#   --correct-root REPLACE_ME_PROJECT_ROOT/eyetracking/
# python ./dyslexia-seqmod-master/baseline/newBaseline.py \
#   --dataset L2 --baseline-model all --sample-level sentence --textpred \
#   --use-optuna --optuna-trials 20 \
#   --labels-file REPLACE_ME_PROJECT_ROOT/eyetracking/data/L2/lhq_labels.csv
python ./dyslexia-seqmod-master/baseline/newBaseline.py \
  --dataset L2 \
  --label label_l2pro_relax \
  --sample-level sentence \
  --baseline-model transformer_encoder \
  --data-root REPLACE_ME_PROJECT_ROOT/eyetracking/data \
  --correct-root REPLACE_ME_PROJECT_ROOT/eyetracking/baseline \
  --labels-file REPLACE_ME_PROJECT_ROOT/eyetracking/data/L2/lhq_labels.csv \
  --smash \
  --smash-runs 1,2,3,4,5 \
  --smash-sequential
  # --load-best-params REPLACE_ME_PROJECT_ROOT/eyetracking/data/newbaseline/transformer_encoder/sentence/label_l2pro_relax/best_params.json \
