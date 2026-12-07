#!/bin/bash
#SBATCH --job-name=st5_vload
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=logs/step6_verify_load.log
# 02_迁移后步骤.md 第 6.4 步（run_step67.sbatch 里这一步因节点没有 /usr/bin/time 而 exit 127，单独重跑）
echo "host $(hostname) start $(date '+%F %T')"
cd ${XVOICE_REPO:-$(pwd)}
${PYTHON:-python} -W ignore ${XVOICE_OUTPUT_DIR:-outputs}/step5_stats/loadtest/verify_load.py
echo "exit $? end $(date '+%F %T')"
