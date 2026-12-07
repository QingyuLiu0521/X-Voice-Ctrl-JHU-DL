#!/bin/bash
# Step6 §8.2: WER / SIM / UTMOS for one system, reusing X-Voice's eval scripts unchanged (src/x_voice/eval/):
#   WER  : utils/run_wer.py (zh Paraformer-zh via funasr, others openai-whisper large-v3; TextNormalizer on; corpus-level)
#          + utils/average_wer.py   -- same calls as utils/cal_wer.sh, single job
#   SIM  : eval_similarity.py (WavLM-large + ECAPA-TDNN, ckpt from the X-Voice README Google Drive link)
#   UTMOS: eval_utmos.py (torch.hub tarepan/SpeechMOS v1.2.0 utmos22_strong)
# Usage: run_quality.sh <wav_dir: <wav_dir>/<lang>/<utt>.wav> [langs]   (GPU required; env <your eval env>)
set -euo pipefail
WAV_DIR=$1
LANGS=${2:-"zh en es de fr"}
TS=${XVOICE_DATA_ROOT:-data}/benchmark/x_voice_eval
WAVLM=${XVOICE_DATA_ROOT:-data}/models/eval/wavlm_large_finetune.pth
PY=${EVAL_PYTHON:-python}
export PATH=${EVAL_ENV_BIN:-$(dirname $(which python))}:$PATH   # ffmpeg (imageio-ffmpeg) for whisper.load_audio
SRC=${XVOICE_REPO:-$(pwd)}/src
export PYTHONPATH=$SRC:${PYTHONPATH:-}
export TORCH_HOME=${XVOICE_DATA_ROOT:-data}/models/torch_hub
export HF_HOME=${XVOICE_DATA_ROOT:-data}/models/hf_home
export MODELSCOPE_CACHE=${XVOICE_DATA_ROOT:-data}/models/modelscope
export XDG_CACHE_HOME=${XVOICE_DATA_ROOT:-data}/models/xdg_cache    # whisper weights (~/.cache/whisper otherwise)
export PYTHONWARNINGS=ignore
cd $SRC/x_voice/eval
Q=$WAV_DIR/quality
mkdir -p $Q
for lang in $LANGS; do
  d=$Q/$lang; mkdir -p $d
  # WER
  $PY utils/get_wav_res_ref_text.py $TS/zero_shot/$lang/text $WAV_DIR/$lang $d/wav_res_ref_text
  $PY utils/run_wer.py $d/wav_res_ref_text $d/wer.out $lang
  $PY utils/average_wer.py $d/wer.out $d/wav_res_ref_text.wer
  # SIM
  find $WAV_DIR/$lang -name '*.wav' | awk -F/ '{f=$NF; sub(/\.wav$/,"",f); print f, $0}' | sort > $d/wav.scp
  $PY eval_similarity.py --wavlm_ckpt_dir $WAVLM --prompt_wavs $TS/zero_shot/$lang/prompt_wav.scp --hyp_wavs $d/wav.scp \
      --log_file $d/spk_simi_scores.txt --num_gpus 1 --decode_dir / --dump_dir $TS
  # UTMOS (writes <audio_dir>/_utmos_results.jsonl)
  $PY eval_utmos.py --audio_dir $WAV_DIR/$lang --ext wav
  cp $WAV_DIR/$lang/_utmos_results.jsonl $d/utmos.jsonl
  echo "[$lang] WER: $(tail -1 $d/wav_res_ref_text.wer)  SIM: $(tail -1 $d/spk_simi_scores.txt)  UTMOS: $(tail -1 $d/utmos.jsonl)"
done
