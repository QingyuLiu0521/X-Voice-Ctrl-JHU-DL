# X-Voice-Ctrl: Word-Level Prosody Control for X-Voice

This folder holds the code for **Part 2** of our EN.520.638 final report: word-level control of
**duration (D), pause (B), pitch (P) and loudness (L)** on top of X-Voice, fine-tuned on the zh/en/es/de/fr part of LEMAS.

The original X-Voice (Part 1 of the report, AAAI 2027) is documented in [`README.md`](README.md). This file covers
only what is new for the controllable model.

## 1. Setup

1. Install X-Voice as described in [`README.md`](README.md) (conda env, PyTorch, `pip install -e .`, espeak-ng).
2. Download the X-Voice Stage-1 checkpoint (`ckpts/XVoice_Base_Stage1/model_600000.safetensors`); see [`ckpts/README.md`](ckpts/README.md).
3. Extra dependencies: `pyworld` and `scipy` for the frame-level extraction helpers (DIO + StoneMask f0, PCHIP /
   Savitzky–Golay smoothing), `uroman` and `torchaudio` (MMS-FA bundle) for alignment, and the X-Voice evaluation
   environment (`src/x_voice/eval/README.md`) for WER / SIM / UTMOS. `librosa` and `jieba` are already X-Voice dependencies.
4. Set these environment variables. Every script has a default, so set only the ones you need:

| Variable | Meaning | Default |
|---|---|---|
| `XVOICE_REPO` | repository root | the repo root / current dir |
| `XVOICE_DATA_ROOT` | holds `LEMAS/`, `benchmark/`, `models/` | `data` |
| `XVOICE_OUTPUT_DIR` | statistics, figures, intermediate outputs | `outputs` |
| `XVOICE_EXTRACT_DIR` | frame-level f0 / loudness helpers (see note below) | `src/x_voice/prosody_data/extract` |
| `UROMAN_DIR` | uroman checkout used by MMS alignment | `tools/uroman` |
| `ESPEAK_LIB_DIR` | directory containing `libespeak-ng.so` (slurm scripts) | — |
| `PYTHON`, `EVAL_PYTHON` | interpreters for training / evaluation envs | `python` |

> **Note (frame-level extraction helpers).** `prepare_prosody_data.py`, `infer_units.py` and `patch_loudness_v2.py`
> import `pitch_interp.py`, `utils.py` (an unmodified copy of CtrlSpeech's `f0_to_coarse` / `loudness_to_coarse`) and
> `extract_lemas_ctrlspeech.py` from `XVOICE_EXTRACT_DIR`. Put these three files in `src/x_voice/prosody_data/extract/`.

The YAML configs read `XVOICE_DATA_ROOT` through Hydra (`${oc.env:XVOICE_DATA_ROOT,data}`).

## 2. Pipeline and mapping to the report

| Step | Code | Report |
|---|---|---|
| 2.1 Attribute extraction on LEMAS | `src/x_voice/prosody_data/prepare_prosody_data.py`, `align_units.py`, `slurm/prepare_prosody.sbatch` | Sec. 4.1, Sec. 5.1 "Training data", Table 7 |
| 2.2 Model (embedding tables, masking) | `src/x_voice/model/prosody.py`, `src/x_voice/model/dataset_prosody.py`, `src/x_voice/model/cfm.py` | Sec. 4.2–4.3, Fig. 2, Tables 2–3 |
| 2.3 Fine-tuning | `src/x_voice/train/train_prosody.py`, `src/x_voice/configs/XVoice_Prosody_S1*.yaml`, `slurm/train_4gpu*.sbatch` | Sec. 5.1, Table 8 |
| 2.4 Benchmark construction | `eval_controllable/mms_align.py`, `extract_attrs.py`, `make_specs.py` | Sec. 5.1 "Benchmark", App. A |
| 2.5 Controllable inference | `eval_controllable/infer_ctrl.py`, `prosody_data/infer_units.py` | Sec. 5.1 |
| 2.6 Control precision | `eval_controllable/score_ctrl.py` | Table 4, Fig. 3, Tables 9–10 |
| 2.7 Quality (WER / SIM / UTMOS) | `eval_controllable/run_quality.sh` | Table 5, Table 11 |

All `eval_controllable/` and `prosody_data/` paths are under `src/x_voice/`.

### 2.1 Attribute extraction (≈179 CPU hours for 72M utterances)

LEMAS is expected under `$XVOICE_DATA_ROOT/LEMAS` with its metadata and word timestamps. The data is processed in
chunks of 200k metadata lines. Each chunk writes one arrow file with the IPA text, unit token ranges and raw D/B
(seconds), P (128 bins), L (64 bins) and masks, plus `stats_<chunk>.json` and `<stem>.duration.npy`.

```bash
cd src/x_voice/prosody_data
python prepare_prosody_data.py --lang de --shard de000 --chunk 0 --chunk-size 200000 \
    --out $XVOICE_DATA_ROOT/LEMAS/xvoice_prosody
```

On slurm, `slurm/prepare_prosody.sbatch` runs one array task per chunk. It reads `<out>/chunks.txt` (one line per chunk:
`<lang> <shard> <chunk>`). Re-running is safe: finished chunks have a `<stem>.done` marker.
`filter_dropmask.py`, `patch_loudness_v2.py` and `make_duration_npy.py` only upgrade arrows built by older versions of
the extractor; new runs of `prepare_prosody_data.py` already include their effects.

### 2.2–2.3 Fine-tuning

Training starts from the X-Voice Stage-1 checkpoint (`ckpts.pretrained_path` in the config) on 4×A100
(global batch = 4 GPUs × 38,400 frames × grad-accum 2).

```bash
accelerate launch --multi_gpu --num_processes 4 --mixed_precision=bf16 \
    src/x_voice/train/train_prosody.py --config-name XVoice_Prosody_S1_NoGate
```

or `sbatch slurm/train_4gpu_nogate.sbatch`. Two configs are provided:

* `XVoice_Prosody_S1_NoGate.yaml`: embeddings added directly, initialised with N(0, 0.02²). This is the design described in
  the report (Sec. 4.2).
* `XVoice_Prosody_S1.yaml`: variant with a learnable scalar gate per attribute (initialised to 0) and N(0,1) tables (gate ablation).

Re-submitting the job resumes from `model_last.pt`. Do not interrupt the first job before the 10K-update DiT freeze ends.

### 2.4 Benchmark (2,500 prompt–target pairs, 500 per language)

Inputs under `$XVOICE_DATA_ROOT/benchmark/`:
`lists/test_prompt.jsonl` and `lists/test_gt.jsonl`, one line per item: `{"id": "<lang>/<utt>", "wav", "text", "lang"}`.
The pairs are taken from the X-Voice zh/en/es/de/fr benchmark (`src/x_voice/eval/README.md`).

```bash
B=$XVOICE_DATA_ROOT/benchmark; E=src/x_voice/eval_controllable
for part in prompt gt; do
  python $E/mms_align.py    --in $B/lists/test_$part.jsonl --out $B/align/$part.jsonl --units partition
  python $E/extract_attrs.py --items $B/lists/test_$part.jsonl --align $B/align/$part.jsonl --out $B/attrs/$part.jsonl
done
python $E/make_specs.py --gt $B/attrs/gt.jsonl --prompt $B/attrs/prompt.jsonl --outdir $B/specs --seed 0
```

`make_specs.py` writes `spec_{free,full,sparse}_seed0.json`: which (unit, attribute) positions are given in each mode.

### 2.5 Inference

```bash
# X-Voice baseline (original weights, no attributes)
python $E/infer_ctrl.py --system xvoice --out runs/xvoice
# vocoder measurement floor (GT mel -> vocoder)
python $E/infer_ctrl.py --system vocoder_recon --out runs/recon
# X-Voice-Ctrl in each mode
for m in free full sparse; do
  python $E/infer_ctrl.py --system ours --mode $m --ckpt <path/to/model_95000.pt> \
      --config src/x_voice/configs/XVoice_Prosody_S1_NoGate.yaml --out runs/ctrl95k_$m
done
```

Settings match the report: 16 Euler steps, w_A = 2.5, w_L = 4.0, seed 0, ground-truth total duration.

### 2.6 Back-test and control precision

Generated speech is re-aligned and re-measured with exactly the training pipeline, then scored:

```bash
R=runs/ctrl95k_full
# items list of the generated wavs: {"id","wav","text","lang"} with wav = $R/<lang>/<utt>.wav
python $E/mms_align.py     --in $R/items.jsonl --out $R/align.jsonl --units partition
python $E/extract_attrs.py --items $R/items.jsonl --align $R/align.jsonl --out $R/attrs.jsonl
python $E/score_ctrl.py --gt $B/attrs/gt.jsonl --gen $R/attrs.jsonl \
    --spec $B/specs/spec_full_seed0.json --system ctrl95k_full --out $R/score_full.json
```

`score_ctrl.py` reports Dur-MAE (ms), Bnd-ER (%), Pit-MAE (semitones), Loud-MAE (dB) and bin-match rates.
Score the sparse positions with `spec_sparse_seed0.json`. Gap closed (Eq. 8 / Fig. 3) is
`(Err_XVoice − Err_sys) / (Err_XVoice − Err_Recon)`, computed from the score files of the three systems.

### 2.7 Quality

```bash
bash src/x_voice/eval_controllable/run_quality.sh runs/ctrl95k_full "zh en es de fr"
```

This reuses the X-Voice evaluation scripts unchanged: Paraformer-zh / Whisper-large-v3 WER, WavLM-ECAPA SIM, and UTMOS.
The WavLM checkpoint is expected at `$XVOICE_DATA_ROOT/models/eval/wavlm_large_finetune.pth`.

## 3. Optional / diagnostic scripts

These were used during development and are not needed to reproduce the main tables:

* `prosody_data/stat_*.py`, `plot_*_per_lang.py`: attribute distributions (e.g. pause-class shares, Sec. 4.1).
* `prosody_data/check_align_*.py`, `eval_controllable/check_lemas_t.py`: alignment sanity checks against LEMAS timestamps
  (the ≈70 ms offset discussed in Sec. 5.4).
* `prosody_data/smoke_*.py`, `check_log_samples.py`, `slurm/check_*.sbatch`, `slurm/smoke_merged_src.sbatch`: smoke tests.
* `prosody_stats()` in `model/prosody.py`: per-table row norm and adjacent-bin cosine similarity, logged during training (Sec. 5.4).
* `src/x_voice/configs/XVoice_Prosody_debug.yaml`: small debug config.
