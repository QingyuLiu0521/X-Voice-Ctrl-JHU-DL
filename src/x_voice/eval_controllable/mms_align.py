# coding=utf-8
"""
Step6 §3.1: MMS-FA word alignment for the controllable-TTS benchmark, following LEMAS's own implementation.

Reference (read-only): LEMAS-Edit gradio_mix.py MMSAlignModel (cloned 1114 to
LEMAS-Edit reference implementation, commit 03868a2):
  - model / tokenizer / aligner = torchaudio.pipelines.MMS_FA bundle: get_model() (default with_star=True,
    normalize_waveform + log_softmax inside), get_tokenizer(), get_aligner()            (gradio_mix.py:366-370)
  - load_wav: mono, peak-normalize (audio / max|audio|), torchaudio.functional.resample to 16 kHz,
    clip to +-0.999                                                                       (gradio_mix.py:521-533)
  - text: uroman romanize_string(lcode=lang), lowercase, keep only [a-z*' ]                (gradio_mix.py:396-407)
  - timestamps: start = len(wav) * span[0].start / n_frames / 16000, end = ... span[-1].end ... (tight intervals,
    end index exclusive, so no off-by-one), score = mean of token scores (probabilities), rounded to 3 decimals
                                                                                          (gradio_mix.py:414-418)
Differences (all required by the benchmark, Step6 §3):
  1. The word list is NOT whitespace-split text: by default it is infer_units.partition(txt)'s words, i.e. exactly
     the units prosody is attached to (zh: one pinyin syllable per character; others: CL-F5 regex words).
     Each word is romanized separately (LEMAS romanizes the joined string then splits; per-word keeps the 1:1
     mapping even when romanization changes the word count). `--units given` reproduces LEMAS exactly
     (joined-string romanization) for the LEMAS_t check.
  2. A word that romanizes to nothing (pure digits / symbols; the MMS dictionary has no digits) is removed from the
     CTC target and output with start/end = null, "unaligned": true -- never invented. LEMAS converts numbers to
     words before aligning; we do not change the text fed to the TTS model.
  3. Timestamps are kept at full precision (LEMAS rounds to 3 decimals); `round3` fields are also written.

Input  (--in): jsonl, one item per line: {"id", "wav", "text", "lang"} (+ "words": [...] for --units given)
Output (--out): jsonl, one line per item:
  {"id","lang","sr","dur","ok","err","words":[{"text","rom","start","end","score","unaligned"}],
   "groups":[{"w":[word idx],"t0","t1","start","end"}]  (partition only; start/end null if any member unaligned)}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
XV = os.path.dirname(HERE)  # .../src/x_voice
UROMAN_DIR = os.environ.get('UROMAN_DIR', 'tools/uroman')
MMS_SR = 16000
_FILTER = re.compile(r"[^a-z*' ]")


def load_audio(path):
    """-> (mono float32 np at native sr, sr). librosa (soundfile, audioread fallback for mp3), as Step4/Step5 do."""
    import librosa
    wav, sr = librosa.load(path, sr=None, mono=True)
    return wav.astype(np.float32), int(sr)


def lemas_wav16(wav: np.ndarray, sr: int) -> torch.Tensor:
    """LEMAS load_wav (gradio_mix.py:521-533) on an already-decoded mono signal."""
    a = wav / max(float(np.max(np.abs(wav))), 1e-9)
    a = torch.from_numpy(np.asarray(a, np.float32))
    if sr != MMS_SR:
        a = torchaudio.functional.resample(a, sr, MMS_SR)
    return torch.clip(a, -0.999, 0.999)


class Romanizer:
    def __init__(self):
        if UROMAN_DIR not in sys.path:
            sys.path.insert(0, UROMAN_DIR)
        import uroman as ur
        self.u = ur.Uroman()

    def word(self, w: str, lang: str) -> str:
        """One word -> MMS token string (may be empty). zh pinyin like 'ni3' loses the tone digit in the filter."""
        r = self.u.romanize_string(w.replace("-", " "), lcode=lang)
        r = _FILTER.sub("", r.lower())
        return re.sub(r"\s+", "", r)

    def lemas_joined(self, words: list[str], lang: str) -> list[str]:
        """Exact LEMAS text path (gradio_mix.py:398-407): join, '-' -> ' ', romanize, filter, split."""
        text = re.sub(r"\s+", " ", " ".join(words).replace("-", " "))
        r = _FILTER.sub("", self.u.romanize_string(text, lcode=lang).lower())
        return re.sub(r"\s+", " ", r).split()


class MMSAligner:
    def __init__(self, device):
        from torchaudio.pipelines import MMS_FA as bundle
        self.device = device
        self.model = bundle.get_model().to(device).eval()
        self.tokenizer = bundle.get_tokenizer()
        self.aligner = bundle.get_aligner()

    @torch.inference_mode()
    def align(self, wav16: torch.Tensor, roms: list[str]):
        """roms: non-empty token strings. -> list of (start, end, score) per rom, seconds."""
        emission, _ = self.model(wav16.unsqueeze(0).to(self.device))
        tokens = self.tokenizer(roms)
        spans = self.aligner(emission[0], tokens)
        n_frames = emission.size(1)
        L = wav16.size(-1)
        out = []
        for sp in spans:
            s = L * sp[0].start / n_frames / MMS_SR
            e = L * sp[-1].end / n_frames / MMS_SR
            sc = sum(x.score for x in sp) / len(sp)
            out.append((float(s), float(e), float(sc)))
        return out


def align_item(it, mode, aligner, rom, part_ctx=None):
    wav, sr = load_audio(it["wav"])
    wav16 = lemas_wav16(wav, sr)
    rec = {"id": it["id"], "lang": it["lang"], "sr": sr, "dur": len(wav) / sr, "ok": False, "err": None}
    groups = None
    if mode == "given":
        words = list(it["words"])
        roms = rom.lemas_joined(words, it["lang"])
        if len(roms) != len(words):
            rec["err"] = f"lemas_rom_count:{len(roms)}!={len(words)}"
            return rec
    else:
        tok, vocab, iu = part_ctx
        _, words, groups = iu.partition(it["text"], it["lang"], tok, vocab)
        roms = [rom.word(w, it["lang"]) for w in words]
    idx = [i for i, r in enumerate(roms) if r]
    if not idx:
        rec["err"] = "no_alignable_word"
        return rec
    try:
        res = aligner.align(wav16, [roms[i] for i in idx])
    except Exception as e:  # e.g. more tokens than frames
        rec["err"] = f"align_fail:{type(e).__name__}:{e}"
        return rec
    W = [{"text": w, "rom": r, "start": None, "end": None, "score": None, "unaligned": True} for w, r in zip(words, roms)]
    for i, (s, e, sc) in zip(idx, res):
        W[i].update(start=s, end=e, score=round(sc, 3), unaligned=False,
                    start_r3=round(s, 3), end_r3=round(e, 3))
    rec["words"] = W
    if groups is not None:
        G = []
        for g in groups:
            mem = [W[i] for i in g["w"]]
            bad = any(m["unaligned"] for m in mem)
            G.append({"w": g["w"], "t0": g["t0"], "t1": g["t1"],
                      "start": None if bad else mem[0]["start"], "end": None if bad else mem[-1]["end"]})
        rec["groups"] = G
    rec["ok"] = True
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", choices=["partition", "given"], default="partition")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    if a.limit:
        items = items[: a.limit]
    done = set()
    if os.path.exists(a.out):  # resume
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8")}
    print(f"device={a.device} torch={torch.__version__} items={len(items)} done={len(done)}", flush=True)
    if a.device.startswith("cuda"):
        print("gpu:", torch.cuda.get_device_name(0), flush=True)
    aligner, rom = MMSAligner(a.device), Romanizer()
    part_ctx = None
    if a.units == "partition":
        sys.path.insert(0, os.path.join(XV, "prosody_data"))
        sys.path.insert(0, os.path.dirname(os.path.dirname(XV)))  # src/ for x_voice.*
        import infer_units as iu
        vocab = iu.load_vocab()
        toks = {}
        part_ctx = (None, vocab, iu)
    t0 = time.time()
    n_ok = 0
    with open(a.out, "a", encoding="utf-8") as fo:
        for k, it in enumerate(items):
            if it["id"] in done:
                continue
            ctx = None
            if part_ctx is not None:
                lang = it["lang"]
                if lang not in toks:
                    toks[lang] = iu.Tok(lang)
                ctx = (toks[lang], vocab, iu)
            try:
                rec = align_item(it, a.units, aligner, rom, ctx)
            except Exception as e:
                rec = {"id": it["id"], "lang": it["lang"], "ok": False, "err": f"{type(e).__name__}:{e}"}
            n_ok += rec["ok"]
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (k + 1) % 100 == 0:
                fo.flush()
                print(f"{k + 1}/{len(items)} ok={n_ok} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE ok={n_ok} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
