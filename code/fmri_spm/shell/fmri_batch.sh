#!/bin/bash
#SBATCH --job-name=fmriprep       # 作业名称
#SBATCH --output=job_output_%j.log   # 输出日志文件名称（%j 代表作业ID）
#SBATCH --error=job_error_%j.err     # 错误日志文件名称
#SBATCH --partition=partition_1      # 使用实际可用的分区名称
#SBATCH --array=2-56          # 被试03-56，最多6个并发
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=200:00:00
#SBATCH --exclude=node1
#SBATCH --nodelist=node5
echo "================================================================"
echo "🚀 fMRIPrep Array Job (sub-$SLURM_ARRAY_TASK_ID / total $SLURM_ARRAY_TASK_COUNT)"
echo "📅 Start: $(date)"
echo "SBATCH_JOB_ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "================================================================"

# ----------------------------
# 配置
# ----------------------------
BIDS_DIR="REPLACE_ME_PROJECT_ROOT/fmri/ds003988"
OUTPUT_DIR="REPLACE_ME_PROJECT_ROOT/fmri/preprocessed"
SUBJECT_ID=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
WORK_DIR="REPLACE_ME_DATA_ROOT/fmri/work/sub-${SUBJECT_ID}"
LICENSE_FILE="REPLACE_ME_FREESURFER_LICENSE"
EXISTING_IMAGE=$(docker images --format "{{.Repository}}:{{.Tag}}" | grep -i "fmriprep" | head -1)
DOCKER_IMAGE="$EXISTING_IMAGE"
LOCK_FILE="/tmp/fmriprep_pull_lock_${USER}.lock"  # 全局锁文件

# ----------------------------
# 目录准备
# ----------------------------
mkdir -p "$OUTPUT_DIR" "$WORK_DIR/tmp"

# ----------------------------
# ⭐ 核心：带锁的镜像检查（避免6个并发作业同时拉取）
# ----------------------------
check_and_pull_image() {
  local image="$1"
  
  # 1. 快速检查：镜像已存在？
  if docker images --format "{{.Repository}}:{{.Tag}}" 2>/dev/null | grep -q "^${image}$"; then
    echo "   ✅ 镜像已缓存: $image"
    return 0
  fi
  
  # 2. 获取锁（避免并发拉取）
  echo "   ⚠️  镜像未缓存，尝试获取拉取锁..."
  local attempts=0
  while ! mkdir "$LOCK_FILE" 2>/dev/null; do
    ((attempts++))
    if [ $attempts -gt 30 ]; then
      echo "   ❌ 获取锁超时（可能其他作业正在拉取），等待30秒后重试..."
      sleep 30
      # 再次检查镜像（可能已被其他作业拉取完成）
      if docker images --format "{{.Repository}}:{{.Tag}}" 2>/dev/null | grep -q "^${image}$"; then
        echo "   ✅ 镜像已被其他作业拉取完成"
        return 0
      fi
      echo "   ❌ 仍无镜像，强制拉取（风险：可能冲突）"
      break
    fi
    sleep 2  # 等待2秒重试
  done
  
  # 3. 拉取镜像（持有锁）
  echo "   🔑 获取锁成功，开始拉取镜像..."
  if docker pull "$image" 2>&1 | tee "$WORK_DIR/docker_pull.log"; then
    echo "   ✅ 镜像拉取成功"
    rmdir "$LOCK_FILE" 2>/dev/null  # 释放锁
    return 0
  else
    echo "   ❌ 镜像拉取失败！"
    rmdir "$LOCK_FILE" 2>/dev/null  # 释放锁
    return 1
  fi
}

# 执行镜像检查/拉取
check_and_pull_image "$DOCKER_IMAGE" || {
  echo "❌ 镜像准备失败，退出"
  exit 1
}

# ----------------------------
# 运行 fMRIPrep
# ----------------------------
echo ""
echo "⚙️  启动 fMRIPrep (sub-$SUBJECT_ID)..."

docker run --rm \
  --user root \
  -v "$BIDS_DIR":/data:ro \
  -v "$OUTPUT_DIR":/out \
  -v "$WORK_DIR":/work \
  -v "$WORK_DIR/tmp":/tmp \
  -v "$LICENSE_FILE":/opt/freesurfer/license.txt:ro \
  "$DOCKER_IMAGE" \
  /data /out participant \
  --participant-label "$SUBJECT_ID" \
  --work-dir /work \
  --fs-license-file /opt/freesurfer/license.txt \
  --output-spaces MNI152NLin2009cAsym:res-2 fsaverage6 \
  --use-aroma \
  --cifti-output 91k \
  --nthreads 8 \
  --mem-mb 16000 \
  --notrack \
  --skip-bids-validation \
  --verbose 2>&1 | tee "$WORK_DIR/runtime.log"


# 清理工作目录
echo "🗑️  开始清理工作目录: $WORK_DIR"
rm -rf "$WORK_DIR"/*
echo "✅ 工作目录已清理"

exit 0