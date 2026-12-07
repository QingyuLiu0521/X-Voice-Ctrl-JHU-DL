# coding=utf-8
"""
Step5 §2 / §6 step 4: LEMAS -> X-Voice training data with word-level prosody (one arrow file per chunk).

Per utterance:
  1. Filter by duration 0.3-30 s (X-Voice model/dataset.py:140)
  2. ipa = PhonemizeTextTokenizer_v6(lang)([txt.strip()])  (same as X-Voice prepare_ipa.py; the text is byte-identical)
  3. align_units: original-text units <-> LEMAS words <-> IPA tokens; on failure the whole utterance is dropped and the reason recorded
  4. Merge into "prosody units": units that share tokens (espeak liaison) or share LEMAS words (e.g. numbers + symbols) are merged into one,
     so that every token carries exactly one set of attributes
  5. Attributes (Step5_train.md §2.5):
       D = e - s (s)            B = s_next - e, clipped to 0 (s); the last unit gets B_mask=0
       P = pitch_interp.word_pitch_ids (DIO f0 log-domain PCHIP + medfilt3 + SG15, mean over the core 80%, f0_to_coarse to 128 bins)
           utterances with <= 1 voiced frame are DROPPED (drop:no_pitch, changed 1109; before: P_mask=0 everywhere)
       L (changed 1105, "L v2"): frame raw dB clipped to [-60, 0], mean of the top-50% frames over [s, e) in dB (mean over all
           frames if < 4) -> L_db; then quantized ONCE with CtrlSpeech loudness_to_coarse -> L (0..63). An utterance with any
           unit of 0 frames (int(100*s) == int(100*e)) is DROPPED (drop:empty_loud_unit, changed 1109; before: L_mask=0).
           (v1 averaged the frame-level bins and rounded again: double quantization + banker's-rounding even-bin sawtooth)
     D and B are stored as raw seconds; quantization happens in the dataset (§2.5)
Output fields: audio_path, text (IPA), duration, language_id  (same as X-Voice)
          + u_t0, u_t1 (token ranges), u_start, u_end (s), D, B, B_mask, P, P_mask, L, L_mask (L_db is computed but not written; 1111)
Also writes stats_<chunk>.json: drop reasons, token-level D histogram (D_j / K_j, 10 ms bins), etc.,
and <stem>.duration.npy (float64 durations of the kept rows, read by model/dataset_prosody.py for the batch sampler).

Usage (one chunk):
  python prepare_prosody_data.py --lang de --shard de000 --chunk 0 --chunk-size 200000 --out data/LEMAS/xvoice_prosody
"""
import argparse
import collections
import functools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train", "datasets"))
from ipa_v6_tokenizer import PhonemizeTextTokenizer, get_ipa_id  # noqa: E402

import align_units as au  # noqa: E402

D_TOK_EDGES = np.arange(0, 1.0 + 0.005, 0.01)  # token-level D histogram, 10 ms bins, last bin = overflow


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return {line[:-1]: i for i, line in enumerate(f)}


class CachedTok:
    """Cache for per-unit phonemization (common words repeat a lot). Full-sentence calls skip the cache and go straight to the original tokenizer."""
    def __init__(self, tok):
        self.tok = tok
        self._one = functools.lru_cache(maxsize=500000)(lambda s: tok([s]))

    def __call__(self, texts):
        return self._one(texts[0]) if len(texts) == 1 else self.tok(texts)


def merge_units(units, rng):
    """Merge units sharing tokens or LEMAS words -> [(t0, t1, j0, j1)], in order."""
    out = []
    for u, (j0, j1) in zip(units, rng):
        t0, t1 = u["t0"], u["t1"]
        if out and (t0 < out[-1][1] or j0 < out[-1][3]):  # overlaps the previous one (shared token / shared LEMAS word)
            a = out[-1]
            out[-1] = (min(a[0], t0), max(a[1], t1), min(a[2], j0), max(a[3], j1))
        else:
            out.append((t0, t1, j0, j1))
    return out


def loud_top50(lb):
    """v1 (kept only for verification by patch_loudness_v2.py): mean of the top-50% frame BINS, rounded."""
    n = len(lb)
    if n == 0:
        return None
    if n < 4:
        return int(round(float(lb.mean())))
    k = max(1, int(n * 0.5))
    return int(round(float(np.partition(lb, n - k)[n - k:].mean())))


DB_FLOOR, DB_MAX = -60.0, 0.0  # = CtrlSpeech loudness_db_floor / loudness_db_max (Extract/utils.py)


def loud_top50_db(db):
    """v2: frame raw dB -> clip [-60, 0] -> mean of the top-50% frames (all frames if < 4) in dB. Returns float dB or None."""
    n = len(db)
    if n == 0:
        return None
    db = np.clip(np.asarray(db, np.float64), DB_FLOOR, DB_MAX)
    if n < 4:
        return float(db.mean())
    k = max(1, int(n * 0.5))
    return float(np.partition(db, n - k)[n - k:].mean())


def word_loudness_v2(db_all, frames, l2c):
    """frames = [(s_fr, e_fr)] per unit -> (L, L_mask, L_db). l2c = CtrlSpeech loudness_to_coarse (quantize once)."""
    L, L_mask, L_db = [], [], []
    for s_fr, e_fr in frames:
        v = loud_top50_db(db_all[s_fr:e_fr]) if e_fr > s_fr else None
        if v is None:
            L.append(0); L_mask.append(0); L_db.append(0.0)
        else:
            L.append(int(l2c(np.array([v]))[0])); L_mask.append(1); L_db.append(v)
    return L, L_mask, L_db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=200000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=os.path.join(HERE, "..", "..", "..", "data", "XVoice_Dataset_ipa_v6", "vocab.txt"))
    ap.add_argument("--extract-dir", default=os.environ.get('XVOICE_EXTRACT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extract')),
                    help="location of pitch_interp.py / utils.py (Step5 Q5 implementation, CtrlSpeech f0_to_coarse)")
    a = ap.parse_args()
    sys.path.insert(0, a.extract_dir)
    import pitch_interp as pi  # noqa: E402
    from utils import loudness_to_coarse  # noqa: E402  (Extract/utils.py, CtrlSpeech verbatim copy; not modified)

    from datasets.arrow_writer import ArrowWriter

    lang = a.lang
    pd = os.path.join(a.data_root, "prosody", lang)
    assert os.path.exists(os.path.join(pd, f"{a.shard}.done")), f"Step4 shard {a.shard} not finished"
    f0 = np.load(os.path.join(pd, f"{a.shard}.f0_hz.npy"), mmap_mode="r")
    loud_db = np.load(os.path.join(pd, f"{a.shard}.loudness_db.npy"), mmap_mode="r")  # raw dB, float16, unclipped
    utt = np.load(os.path.join(pd, f"{a.shard}.utt.npy"))
    seg = np.load(os.path.join(pd, f"{a.shard}.seg.npy"), mmap_mode="r")
    word_end = np.append(utt[1:, 3], len(seg))
    row_of_line = {int(r[0]): i for i, r in enumerate(utt)}

    lo, hi = a.chunk * a.chunk_size, (a.chunk + 1) * a.chunk_size
    odir = os.path.join(a.out, lang)
    os.makedirs(odir, exist_ok=True)
    stem = f"{a.shard}_c{a.chunk:03d}"
    done = os.path.join(odir, f"{stem}.done")
    if os.path.exists(done):
        print("already done", stem); return

    vocab = load_vocab(a.vocab)
    tok = PhonemizeTextTokenizer(language=get_ipa_id(lang), with_stress=True)
    ctok = CachedTok(tok)
    stats = collections.Counter()
    dtok_hist = np.zeros(len(D_TOK_EDGES) - 1, np.int64)
    t_start = time.time()
    tmp = os.path.join(odir, f"{stem}.arrow.tmp")
    kept_dur = []  # -> <stem>.duration.npy sidecar for the training sampler (model/dataset_prosody.py)
    with ArrowWriter(path=tmp) as writer, open(os.path.join(a.data_root, "metadata", lang, f"{a.shard}.jsonl"), encoding="utf-8") as fin:
        for line_no, line in enumerate(fin):
            if line_no < lo:
                continue
            if line_no >= hi:
                break
            stats["lines"] += 1
            if line_no not in row_of_line:
                stats["drop:no_prosody"] += 1; continue
            d = json.loads(line)
            if not (0.3 <= d["dur"] <= 30):
                stats["drop:duration"] += 1; continue
            Wd = d["align"]["words"]
            W = [w["word"] for w in Wd]
            i = row_of_line[line_no]
            _, nfr, off, w0 = (int(v) for v in utt[i])
            sg = seg[w0:int(word_end[i])]
            if len(sg) != len(W) or not W:
                stats["drop:seg_mismatch"] += 1; continue
            txt = d["txt"].strip()
            try:
                ipa = tok([txt])
                if lang == "zh":
                    units = au.units_zh(ipa, vocab)
                    rng, _ = au.align_zh_to_lemas(units, W)
                else:
                    units = au.units_espeak(txt, ipa, ctok, vocab, lang2=lang)
                    rng = au.align_text_units_to_lemas(units, W)
            except (ValueError, AssertionError) as e:
                stats["drop:" + str(e).split(":")[0]] += 1; continue
            pu = merge_units(units, rng)
            if len(pu) == 0:
                stats["drop:no_units"] += 1; continue
            u_start = [float(Wd[j0]["start"]) for (_, _, j0, _) in pu]
            u_end = [float(Wd[j1 - 1]["end"]) for (_, _, _, j1) in pu]
            D = [max(0.0, e - s) for s, e in zip(u_start, u_end)]
            B = [max(0.0, u_start[k + 1] - u_end[k]) for k in range(len(pu) - 1)] + [0.0]
            B_mask = [1] * (len(pu) - 1) + [0]
            ff = np.asarray(f0[off:off + nfr], np.float64)
            ids, _ = pi.word_pitch_ids(ff, [{"start": s, "end": e} for s, e in zip(u_start, u_end)])
            if ids is None:  # <= 1 voiced frame in the whole utterance (1109: drop instead of P_mask=0)
                stats["drop:no_pitch"] += 1; continue
            P, P_mask = [int(x) for x in ids], [1] * len(pu)
            db_all = np.asarray(loud_db[off:off + nfr], np.float64)
            L, L_mask, _ = word_loudness_v2(db_all, [(int(sg[j0][0]), int(sg[j1 - 1][1])) for (_, _, j0, j1) in pu],
                                               loudness_to_coarse)
            if 0 in L_mask:  # some unit has an empty frame interval (1109: drop instead of L_mask=0)
                stats["drop:empty_loud_unit"] += 1; continue
            stats["units"] += len(pu)
            for (t0, t1, _, _), dd in zip(pu, D):
                dtok_hist[min(int(dd / max(t1 - t0, 1) / 0.01), len(dtok_hist) - 1)] += 1
            writer.write({
                "audio_path": os.path.join(a.data_root, "speech", lang, d["audio"]),
                "text": ipa, "duration": float(d["dur"]), "language_id": lang,
                "u_t0": [p[0] for p in pu], "u_t1": [p[1] for p in pu],
                "u_start": u_start, "u_end": u_end,
                "D": D, "B": B, "B_mask": B_mask, "P": P, "P_mask": P_mask, "L": L, "L_mask": L_mask,
            })
            stats["kept"] += 1
            kept_dur.append(float(d["dur"]))
        writer.finalize()  # same as X-Voice prepare_ipa.py:215; without it the arrow file is empty (the first smoke test wrote 0-byte files)
    os.replace(tmp, os.path.join(odir, f"{stem}.arrow"))
    # duration sidecar (same format as dataset_prosody.write_duration_sidecar; written after the arrow so its mtime is newer)
    np.save(os.path.join(odir, f"{stem}.duration.tmp.npy"), np.asarray(kept_dur, np.float64))
    os.replace(os.path.join(odir, f"{stem}.duration.tmp.npy"), os.path.join(odir, f"{stem}.duration.npy"))
    out_stats = dict(stats)
    out_stats["sec"] = round(time.time() - t_start, 1)
    out_stats["align_version"] = getattr(au, "ALIGN_VERSION", 1)
    out_stats["loud_version"] = 2  # chunks without this field were produced with v1 (non-zh ones must be rerun)
    out_stats["dtok_hist_10ms"] = dtok_hist.tolist()
    json.dump(out_stats, open(os.path.join(odir, f"{stem}.stats.json"), "w"), indent=1)
    open(done, "w").write("ok\n")
    print(stem, {k: v for k, v in out_stats.items() if k != "dtok_hist_10ms"})


if __name__ == "__main__":
    main()
