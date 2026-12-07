# coding=utf-8
"""
Step6 §4: unit-level prosody attributes for the benchmark (prompt A, GT B, and generated speech -- all the same code).

Same pipeline as training (prepare_prosody_data.py) via infer_units.prompt_units_from_audio's primitives:
  f0 (DIO+StoneMask) and A-weighted dB at 16 kHz / 100 fps (Extract/extract_lemas_ctrlspeech.extract), cast to float16
  like the Step4 .npy files; P = pitch_interp.word_pitch_ids, L = prepare_prosody_data.word_loudness_v2.
In addition to the bins it writes the continuous values the MAE metrics need (Step6 §4.2, §8.1):
  D_s, B_s (seconds), P_hz (exp of pitch_interp.word_log_f0, the value word_pitch_ids quantizes), L_db (dB before
  loudness_to_coarse). Every item is cross-checked against infer_units.prompt_units_from_audio: the bins and masks must
  be identical, otherwise the item is marked err="mismatch_vs_prompt_units" (no silent divergence).

Input : --items  jsonl {"id","wav","text","lang"} ; --align jsonl from mms_align.py (--units partition)
Output: --out    jsonl {"id","lang","ok","err","voiced","units":[{t0,t1,start,end,D_s,B_s,D_bin,B_cls,B_mask,
                         P,P_hz,P_mask,L,L_db,L_mask}]}
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(XV, "prosody_data"))
sys.path.insert(0, os.path.dirname(os.path.dirname(XV)))  # src/

_CTX = {}


def _ctx(lang):
    import infer_units as iu
    if "vocab" not in _CTX:
        _CTX["vocab"] = iu.load_vocab()
    if lang not in _CTX:
        _CTX[lang] = iu.Tok(lang)
    return iu, _CTX[lang], _CTX["vocab"]


def units_raw(txt, lang, tok, vocab, wav, sr, word_times):
    """Mirror of infer_units.prompt_units_from_audio (:138-172) that also returns continuous values."""
    import librosa
    import infer_units as iu
    from x_voice.model.prosody import ProsodyConfig, quant_b, quant_d
    if iu.EXTRACT_DIR not in sys.path:
        sys.path.insert(0, iu.EXTRACT_DIR)
    import pitch_interp as pi
    import extract_lemas_ctrlspeech as ex
    from prepare_prosody_data import word_loudness_v2
    pl = iu._extract_utils()
    cfg = ProsodyConfig()
    ipa, words, groups = iu.partition(txt, lang, tok, vocab)
    if len(word_times) != len(words):
        raise ValueError(f"got {len(word_times)} word times for {len(words)} words")
    wav = np.asarray(wav, np.float32)
    if sr != ex.SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=ex.SR)
    f0_hz, _, loud_db, _ = ex.extract(wav)
    f0_hz, loud_db = np.asarray(f0_hz, np.float16), np.asarray(loud_db, np.float16)
    s = [float(word_times[g["w"][0]][0]) for g in groups]
    e = [float(word_times[g["w"][-1]][1]) for g in groups]
    D = [max(0.0, b - a) for a, b in zip(s, e)]
    B = [max(0.0, s[k + 1] - e[k]) for k in range(len(groups) - 1)] + [0.0]
    f064 = np.asarray(f0_hz, np.float64)
    ids, curve = pi.word_pitch_ids(f064, [{"start": a, "end": b} for a, b in zip(s, e)])
    hz = [math.exp(pi.word_log_f0(curve, a, b)) for a, b in zip(s, e)] if curve is not None else [None] * len(s)
    L, L_mask, L_db = word_loudness_v2(np.asarray(loud_db, np.float64), [(int(a * 100), int(b * 100)) for a, b in zip(s, e)],
                                       pl.loudness_to_coarse)
    units = []
    for k, g in enumerate(groups):
        K = g["t1"] - g["t0"]
        units.append({"t0": g["t0"], "t1": g["t1"], "start": s[k], "end": e[k],
                      "D_s": D[k], "D_bin": int(quant_d(D[k] / K, cfg)),
                      "B_s": B[k], "B_cls": int(quant_b(B[k], cfg)), "B_mask": int(k < len(groups) - 1),
                      "P": int(ids[k]) if ids is not None else 0, "P_hz": hz[k], "P_mask": int(ids is not None),
                      "L": int(L[k]), "L_db": float(L_db[k]), "L_mask": int(L_mask[k])})
    return {"voiced": ids is not None, "units": units}


def work(args):
    it, al = args
    rec = {"id": it["id"], "lang": it["lang"], "ok": False, "err": None}
    try:
        if al is None or not al.get("ok"):
            rec["err"] = "align_not_ok:" + str(al.get("err") if al else None)
            return rec
        if any(w["unaligned"] for w in al["words"]):
            rec["err"] = "has_unaligned_word"
            return rec
        import librosa
        iu, tok, vocab = _ctx(it["lang"])
        wav, sr = librosa.load(it["wav"], sr=None)
        wt = [(w["start"], w["end"]) for w in al["words"]]
        r = units_raw(it["text"], it["lang"], tok, vocab, wav, sr, wt)
        ref = iu.prompt_units_from_audio(it["text"], it["lang"], tok, vocab, wav, sr, wt)
        for u, v, g in zip(r["units"], ref["units"], ref["given"]):
            if (u["P"], u["L"], u["P_mask"], u["L_mask"]) != (v["P"], v["L"], g["P"], g["L"]) or abs(u["D_s"] - v["D"]) > 1e-9 \
                    or abs(u["B_s"] - v["B"]) > 1e-9:
                rec["err"] = "mismatch_vs_prompt_units"
                return rec
        rec.update(r)
        rec["ok"] = True
    except Exception as e:
        rec["err"] = f"{type(e).__name__}:{e}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--align", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    al = {}
    for l in open(a.align, encoding="utf-8"):
        r = json.loads(l)
        al[r["id"]] = r
    jobs = [(it, al.get(it["id"])) for it in items]
    n_ok = 0
    with mp.get_context("fork").Pool(a.workers) as pool, open(a.out + ".tmp", "w", encoding="utf-8") as fo:
        for k, rec in enumerate(pool.imap(work, jobs, chunksize=4)):
            n_ok += rec["ok"]
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (k + 1) % 500 == 0:
                print(f"{k + 1}/{len(jobs)} ok={n_ok}", flush=True)
    os.replace(a.out + ".tmp", a.out)
    print(f"DONE {n_ok}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
