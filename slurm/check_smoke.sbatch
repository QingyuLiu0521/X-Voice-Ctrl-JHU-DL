#!/bin/bash
# 02_迁移后步骤.md 第 7 步重跑（1113）：cond_fusion 修复 + quant_d +1e-6 之后的 CPU 前向冒烟测试。
# 期望：日志里 "loaded 372 tensors into original"（修复前 smoke 自己的加载没过滤 cond_fusion，所以之前也是 372；
#       新增断言保证 cond_fusion 已加载），T1 α=0 max|Δ| = 0.0，最后 "ALL SMOKE TESTS PASSED"。
#SBATCH --job-name=st5_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/check_smoke_%j.log

export PHONEMIZER_ESPEAK_LIBRARY=${ESPEAK_LIB_DIR}/libespeak-ng.so
export LD_LIBRARY_PATH=${ESPEAK_LIB_DIR}
export OMP_NUM_THREADS=8
echo "host $(hostname) start $(date '+%F %T')"
cd ${XVOICE_REPO:-$(pwd)}
${PYTHON:-python} -W ignore src/x_voice/prosody_data/smoke_forward.py
echo "exit $? end $(date '+%F %T')"
