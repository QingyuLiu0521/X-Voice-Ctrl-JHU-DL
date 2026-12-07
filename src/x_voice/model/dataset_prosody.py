# coding=utf-8
"""
Step5: dataset over the LEMAS + word-level prosody arrows (produced by prosody_data/prepare_prosody_data.py).

Matches X-Voice CustomDataset (model/dataset.py:83-167): mel, text (IPA string), language_id, and the 0.3-30 s filter;
additionally returns unit-level prosody, collated by collate_fn_prosody into batch["prosody_units"] (list[dict]).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from datasets import Dataset as Dataset_
from datasets import concatenate_datasets
from torch.utils.data import Dataset

from x_voice.model.modules import MelSpec
from x_voice.model.utils import default

UNIT_KEYS = ("u_t0", "u_t1", "u_start", "u_end", "D", "B", "B_mask", "P", "P_mask", "L", "L_mask")


class ProsodyDataset(Dataset):
    def __init__(self, data, durations, target_sample_rate=24_000, hop_length=256, n_mel_channels=100,
                 n_fft=1024, win_length=1024, mel_spec_type="vocos", mel_spec_module=None, drop_single_unit=False, drop_masked=True):
        self.data = data
        self.durations = durations
        self.target_sample_rate = target_sample_rate
        self.hop_length = hop_length
        self.drop_single_unit = drop_single_unit
        self.drop_masked = drop_masked
        self.mel_spectrogram = default(mel_spec_module, MelSpec(
            n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mel_channels=n_mel_channels,
            target_sample_rate=target_sample_rate, mel_spec_type=mel_spec_type))

    def get_frame_len(self, index):  # used by DynamicBatchSampler; durations is a float64 np.ndarray (load_dataset_prosody)
        return float(self.durations[index]) * self.target_sample_rate / self.hop_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        while True:
            row = self.data[index]
            ok = 0.3 <= row["duration"] <= 30
            if ok and self.drop_single_unit and len(row["u_t0"]) < 2:  # ProsodyConfig.single_unit == "drop"
                ok = False
            if ok and self.drop_masked and (not any(row["P_mask"]) or 0 in row["L_mask"]):
                # 1109: skip utterances with no pitch at all (<= 1 voiced frame) or with a unit of 0 loudness frames.
                # New arrows from prepare_prosody_data.py no longer contain them; this covers the arrows built before 1109.
                ok = False
            if ok:
                break
            index = (index + 1) % len(self.data)
        audio, sr = torchaudio.load(row["audio_path"])
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        if sr != self.target_sample_rate:
            audio = torchaudio.transforms.Resample(sr, self.target_sample_rate)(audio)
        mel = self.mel_spectrogram(audio).squeeze(0)
        return {"mel_spec": mel, "text": row["text"], "language_id": row["language_id"],
                "prosody": {k: row[k] for k in UNIT_KEYS}}


def collate_fn_prosody(batch):
    """Same as X-Voice collate_fn (model/dataset.py:606-630), plus prosody_units."""
    mel_specs = [item["mel_spec"].squeeze(0) for item in batch]
    mel_lengths = torch.LongTensor([spec.shape[-1] for spec in mel_specs])
    max_mel_length = mel_lengths.amax()
    mel_specs = torch.stack([F.pad(s, (0, max_mel_length - s.size(-1)), value=0) for s in mel_specs])
    text = [item["text"] for item in batch]
    return dict(mel=mel_specs, mel_lengths=mel_lengths, text=text,
                text_lengths=torch.LongTensor([len(t) for t in text]),
                language_ids=[item["language_id"] for item in batch],
                prosody_units=[item["prosody"] for item in batch])


def duration_sidecar(arrow_path: str) -> str:
    """<stem>.arrow -> <stem>.duration.npy (float64, one value per arrow row, same order)."""
    return arrow_path[: -len(".arrow")] + ".duration.npy"


def write_duration_sidecar(arrow_path: str, durations) -> str:
    p = duration_sidecar(arrow_path)
    tmp = p[: -len(".npy")] + ".tmp.npy"
    np.save(tmp, np.asarray(durations, np.float64))
    os.replace(tmp, p)
    return p


def _part_durations(arrow_path: str, part) -> tuple[np.ndarray, bool]:
    """Durations of one arrow. Uses the sidecar when it is at least as new as the arrow and has the same row count;
    otherwise falls back to reading the arrow's duration column in one shot (slow cold on NFS: ~0.7 s per 200k rows)."""
    p = duration_sidecar(arrow_path)
    if os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(arrow_path):
        d = np.load(p)
        if len(d) == len(part):
            return d, True
    return part.data.column("duration").to_numpy().astype(np.float64), False


def load_dataset_prosody(arrow_root: str, langs: list[str], mel_spec_kwargs: dict = dict(), drop_single_unit=False):
    """arrow_root/<lang>/*.arrow -> concatenated in order.
    Durations (for DynamicBatchSampler) come from the <stem>.duration.npy sidecars (prosody_data/make_duration_npy.py),
    like X-Voice's duration.json. NOT data["duration"]: with datasets>=4 that is a lazy Column, and the sampler's
    per-row get_frame_len(idx) then goes through datasets row formatting for every one of the ~72M rows."""
    parts, durs, n_side = [], [], 0
    for l in langs:
        fs = sorted(glob.glob(os.path.join(arrow_root, l, "*.arrow")))
        assert fs, f"no arrow under {arrow_root}/{l}"
        for f in fs:
            part = Dataset_.from_file(f)
            d, ok = _part_durations(f, part)
            parts.append(part); durs.append(d); n_side += ok
    if n_side < len(parts):
        print(f"[ProsodyDataset] WARNING: {len(parts) - n_side}/{len(parts)} arrows have no valid duration sidecar; "
              f"read from the arrow instead (run prosody_data/make_duration_npy.py)")
    data = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    durations = np.concatenate(durs)
    assert len(durations) == len(data), f"durations {len(durations)} != rows {len(data)}"
    print(f"[ProsodyDataset] {len(data)} rows from {len(parts)} arrow files, {float(durations.sum()) / 3600:.1f} h")
    ds = ProsodyDataset(data, durations, drop_single_unit=drop_single_unit, **mel_spec_kwargs)
    ds.collate_fn = collate_fn_prosody  # Trainer picks this up (model/trainer.py)
    return ds
