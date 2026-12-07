#!/bin/bash
# 1114: CPU check of the new trainer.py log_samples (reverse=True, gen_free + gen_control), online weights of model_last.pt.
# Expect: "LOG_SAMPLES CHECK PASSED"; wavs in X-Voice/logs/check_log_samples/{zh,en}_{ref,gen_free,gen_control}.wav
#SBATCH --job-name=st5_logsamp
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=logs/check_log_samples_%j.log

export PHONEMIZER_ESPEAK_LIBRARY=${ESPEAK_LIB_DIR}/libespeak-ng.so
export LD_LIBRARY_PATH=${ESPEAK_LIB_DIR}
export OMP_NUM_THREADS=16
echo "host $(hostname) start $(date '+%F %T')"
cd ${XVOICE_REPO:-$(pwd)}
${PYTHON:-python} -W ignore src/x_voice/prosody_data/check_log_samples.py 32
echo "exit $? end $(date '+%F %T')"
