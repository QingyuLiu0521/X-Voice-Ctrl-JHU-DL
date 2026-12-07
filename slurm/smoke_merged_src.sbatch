#!/bin/bash
# 1117: CPU smoke test of the merged src (staging_1116_clsp/merged/src = CLSP src incl. Step6 eval + Step7 gate switch,
#       overlaid with SKIPJACK-local trainer/log_samples and path-only changes), BEFORE it replaces X-Voice/src.
# PYTHONPATH puts the merged src first, so `import x_voice` resolves there (checked by the first python line).
# Tests:
#   1. smoke_forward.py --config XVoice_Prosody_S1.yaml          (use_gate=true;  expect "ALL SMOKE TESTS PASSED")
#   2. smoke_forward.py --config XVoice_Prosody_S1_NoGate.yaml   (use_gate=false; expect "ALL SMOKE TESTS PASSED")
#   3. check_log_samples.py 32  (trainer log_samples: reverse=True, gen_free + gen_control, online weights of model_last.pt;
#      expect "LOG_SAMPLES CHECK PASSED"; wavs -> X-Voice/logs/check_log_samples/)
# Final line "MERGED SRC SMOKE: ALL 3 PASSED" only if all three pass.
#SBATCH --job-name=st7_smoke_merged
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=logs/smoke_merged_src_%j.log

set -eo pipefail
XV=${XVOICE_REPO:-$(pwd)}
MS=${MERGED_SRC}
PY="${PYTHON:-python} -W ignore"
export PYTHONPATH=$MS:${PYTHONPATH:-}
export PHONEMIZER_ESPEAK_LIBRARY=${ESPEAK_LIB_DIR}/libespeak-ng.so
export LD_LIBRARY_PATH=${ESPEAK_LIB_DIR}:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore
cd $XV
echo "host $(hostname)  job ${SLURM_JOB_ID}  start $(date '+%F %T')"

# x_voice is a namespace package (no __init__.py): check __path__[0] and a regular subpackage instead of __file__
$PY -c "import sys, x_voice, x_voice.model as m; print('x_voice path', list(x_voice.__path__)); print('x_voice.model from', m.__file__); sys.exit(0 if x_voice.__path__[0].startswith('$MS') and m.__file__.startswith('$MS') else 1)"

echo "===== 1. smoke_forward S1 (gate) $(date '+%T')"
$PY $MS/x_voice/prosody_data/smoke_forward.py --config $MS/x_voice/configs/XVoice_Prosody_S1.yaml
echo "===== 2. smoke_forward NoGate $(date '+%T')"
$PY $MS/x_voice/prosody_data/smoke_forward.py --config $MS/x_voice/configs/XVoice_Prosody_S1_NoGate.yaml
echo "===== 3. check_log_samples $(date '+%T')"
$PY $MS/x_voice/prosody_data/check_log_samples.py 32

echo "MERGED SRC SMOKE: ALL 3 PASSED  end $(date '+%F %T')"
