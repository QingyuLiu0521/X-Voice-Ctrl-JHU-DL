#!/bin/bash
# Step7 无门控消融：4 × A100，XVoice_Prosody_S1_NoGate（Implemention/Step7_gate_ablation.md）；从 X-Voice s1 model_600000 重新微调，保存到 ckpts/XVoice_Prosody_S1_NoGate_vocos_ipa_v6_XVoice_Dataset
# 全局 batch = 4 GPU × 38400 帧 × grad_accum 2 = 307200 帧（与 X-Voice 8 卡相同）
# 续训：直接重新 sbatch 本脚本，trainer 会从 ckpts/<save_dir>/model_last.pt 接着训（每 5000 updates 覆盖一次）。
#   注意：冻结（前 freeze_update=10000 updates）只在首次从 X-Voice ckpt 启动时触发，第一个作业不要在 10k 之前中断。
#   若 model_last.pt 损坏导致 torch.load 报错：删掉它，会从最新的 model_<N>.pt 续训（最多退回 50k）。
# 时限设 2-23:30:00（比分区上限 3 天短 30 分钟），降低在写 model_last.pt 时被杀的概率。
#SBATCH --job-name=xv_prosody_nogate
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=72
#SBATCH --mem=400G
#SBATCH --time=2-23:30:00
#SBATCH --output=logs/train_nogate_%j.log

set -eo pipefail
XV=${XVOICE_REPO:-$(pwd)}
ENV=${CONDA_PREFIX}
export PATH=$ENV/bin:$PATH
export PHONEMIZER_ESPEAK_LIBRARY=${ESPEAK_LIB_DIR}/libespeak-ng.so
export LD_LIBRARY_PATH=${ESPEAK_LIB_DIR}:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=4
export PYTHONWARNINGS=ignore

cd $XV
echo "host $(hostname)  job ${SLURM_JOB_ID}  start $(date '+%F %T')"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import torch, accelerate; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'accelerate', accelerate.__version__)"

accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision=bf16 --dynamo_backend no \
    src/x_voice/train/train_prosody.py --config-name XVoice_Prosody_S1_NoGate

echo "end $(date '+%F %T')"
