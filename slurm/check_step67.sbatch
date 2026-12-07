#!/bin/bash
#SBATCH --job-name=st5_step67
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=logs/step67_%j.log
# 02_迁移后步骤.md 第 6.3 / 6.4 / 7 步，各自的输出另写到同目录的 step6_audio.log / step6_verify_load.log / step7_smoke.log
L=${XVOICE_OUTPUT_DIR:-outputs}/step5_stats/loadtest
PY="${PYTHON:-python} -W ignore"
export PHONEMIZER_ESPEAK_LIBRARY=${ESPEAK_LIB_DIR}/libespeak-ng.so LD_LIBRARY_PATH=${ESPEAK_LIB_DIR}
export OMP_NUM_THREADS=8
echo "host $(hostname) start $(date '+%F %T')"
$PY $L/check_audio.py > $L/step6_audio.log 2>&1; echo "6.3 exit $?"
$PY $L/verify_load.py > $L/step6_verify_load.log 2>&1; echo "6.4 exit $?"
cd ${XVOICE_REPO:-$(pwd)}
$PY src/x_voice/prosody_data/smoke_forward.py > $L/step7_smoke.log 2>&1; echo "7 exit $?"
echo "end $(date '+%F %T')"
