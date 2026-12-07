#!/bin/bash
#SBATCH --job-name=st5_prep
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --array=0-397%150
#SBATCH --output=logs/%a.log
# Step5 §6 step 4（SKIPJACK 版，改自 CLSP 的 run.sbatch）: one array task per chunk (200k metadata lines); resumable via <stem>.done
OUT=${XVOICE_DATA_ROOT:-data}/LEMAS/xvoice_prosody
read LANG SHARD CHUNK <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $OUT/chunks.txt)"
export PHONEMIZER_ESPEAK_LIBRARY=${ESPEAK_LIB_DIR}/libespeak-ng.so LD_LIBRARY_PATH=${ESPEAK_LIB_DIR}
echo "host $(hostname)  task ${SLURM_ARRAY_TASK_ID}: $LANG $SHARD $CHUNK  start $(date '+%F %T')"
cd ${XVOICE_REPO:-$(pwd)}/src/x_voice/prosody_data
${PYTHON:-python} -W ignore prepare_prosody_data.py --data-root ${XVOICE_DATA_ROOT:-data}/LEMAS --lang $LANG --shard $SHARD --chunk $CHUNK --chunk-size 200000 --out $OUT
echo "end $(date '+%F %T')"
