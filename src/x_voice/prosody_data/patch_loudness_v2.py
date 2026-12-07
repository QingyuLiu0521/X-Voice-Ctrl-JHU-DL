# coding=utf-8
"""
Rewrite L / L_mask in an existing Step4 chunk arrow with the "L v2" rule (aggregate raw dB, then quantize once),
WITHOUT re-running phonemization / alignment (those took ~179 CPU-h). Adds the L_db column.

Rule = prepare_prosody_data.word_loudness_v2 (same function, imported). Frame interval of a unit is
[int(100 * u_start), int(100 * u_end)), which equals seg[j0][0], seg[j1-1][1] in prepare_prosody_data
(Extract/extract_lemas_ctrlspeech.py: seg = (int(start*100), int(end*100))).

Self-check on EVERY row: the v1 value recomputed from <shard>.loudness.npy with the v1 rule must equal the stored L,
and L_mask must be unchanged; otherwise the chunk fails and the original arrow is kept.

Usage:
  python patch_loudness_v2.py --lang de --shard de000 --chunk 0               # in place (tmp + os.replace), writes <stem>.loudv2.done
  python patch_loudness_v2.py --lang de --shard de000 --chunk 0 --out-dir X --limit-lines 3000   # smoke: write elsewhere
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACT = os.environ.get('XVOICE_EXTRACT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extract'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS")
    ap.add_argument("--arrow-root", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS/xvoice_prosody")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--chunk-size", type=int, default=200000)
    ap.add_argument("--out-dir", default=None, help="default: in place under arrow-root/<lang>")
    ap.add_argument("--limit-lines", type=int, default=None, help="smoke: only keep rows whose metadata line < chunk_start + N")
    a = ap.parse_args()

    sys.path.insert(0, EXTRACT)
    from utils import loudness_to_coarse  # CtrlSpeech verbatim copy, not modified
    sys.path.insert(0, HERE)
    from prepare_prosody_data import loud_top50, word_loudness_v2
    from datasets import Dataset
    from datasets.arrow_writer import ArrowWriter

    lang = a.lang
    stem = f"{a.shard}_c{a.chunk:03d}"
    src_dir = os.path.join(a.arrow_root, lang)
    out_dir = a.out_dir or src_dir
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, f"{stem}.loudv2.done")
    if os.path.exists(done):
        print("already done", stem); return
    src = os.path.join(src_dir, f"{stem}.arrow")
    t0 = time.time()

    pd = os.path.join(a.data_root, "prosody", lang)
    loud = np.load(os.path.join(pd, f"{a.shard}.loudness.npy"), mmap_mode="r")
    loud_db = np.load(os.path.join(pd, f"{a.shard}.loudness_db.npy"), mmap_mode="r")
    utt = np.load(os.path.join(pd, f"{a.shard}.utt.npy"))
    row_of_line = {int(r[0]): i for i, r in enumerate(utt)}

    lo, hi = a.chunk * a.chunk_size, (a.chunk + 1) * a.chunk_size
    if a.limit_lines is not None:
        hi = min(hi, lo + a.limit_lines)
    line_of_audio = {}
    with open(os.path.join(a.data_root, "metadata", lang, f"{a.shard}.jsonl"), encoding="utf-8") as fin:
        for line_no, line in enumerate(fin):
            if line_no < lo:
                continue
            if line_no >= hi:
                break
            ap_ = os.path.join(a.data_root, "speech", lang, json.loads(line)["audio"])
            assert ap_ not in line_of_audio, f"duplicate audio path {ap_}"
            line_of_audio[ap_] = line_no

    ds = Dataset.from_file(src)
    assert "L_db" not in ds.column_names, f"{stem} already has L_db"
    st = collections.Counter()
    hist_v1 = np.zeros(64, np.int64)
    hist_v2 = np.zeros(64, np.int64)
    dl_hist = collections.Counter()
    tmp = os.path.join(out_dir, f"{stem}.arrow.loudv2.tmp")
    with ArrowWriter(path=tmp) as writer:
        for batch in ds.iter(batch_size=2000):
            keep = []
            newL, newM, newDB = [], [], []
            for r in range(len(batch["audio_path"])):
                line_no = line_of_audio.get(batch["audio_path"][r])
                if line_no is None:
                    if a.limit_lines is not None:
                        continue
                    raise RuntimeError(f"{stem}: audio_path not found in metadata lines [{lo},{hi}): {batch['audio_path'][r]}")
                _, nfr, off, _ = (int(v) for v in utt[row_of_line[line_no]])
                frames = [(int(s * 100), int(e * 100)) for s, e in zip(batch["u_start"][r], batch["u_end"][r])]
                # self-check against the stored v1 values
                lb = np.asarray(loud[off:off + nfr], np.float64)
                for (s_fr, e_fr), l_old, m_old in zip(frames, batch["L"][r], batch["L_mask"][r]):
                    v1 = loud_top50(lb[s_fr:e_fr]) if e_fr > s_fr else None
                    if (v1 is None) != (m_old == 0) or (v1 is not None and v1 != l_old):
                        raise RuntimeError(f"{stem}: v1 self-check failed at {batch['audio_path'][r]} frames {s_fr}-{e_fr}: "
                                           f"stored L={l_old} mask={m_old}, recomputed {v1}")
                L, M, DB = word_loudness_v2(np.asarray(loud_db[off:off + nfr], np.float64), frames, loudness_to_coarse)
                assert M == list(batch["L_mask"][r]), f"{stem}: L_mask changed at {batch['audio_path'][r]}"
                for l_old, l_new, m in zip(batch["L"][r], L, M):
                    if m:
                        hist_v1[l_old] += 1; hist_v2[l_new] += 1
                        dl_hist[int(l_new) - int(l_old)] += 1
                st["rows"] += 1
                keep.append(r); newL.append(L); newM.append(M); newDB.append(DB)
            if not keep:
                continue
            out = {k: [batch[k][r] for r in keep] for k in batch}
            out["L"], out["L_mask"], out["L_db"] = newL, newM, newDB
            writer.write_batch(out)
        writer.finalize()
    if a.limit_lines is None:
        assert st["rows"] == len(ds), f"{stem}: wrote {st['rows']} rows, source has {len(ds)}"
        os.replace(tmp, os.path.join(out_dir, f"{stem}.arrow"))
    else:
        os.replace(tmp, os.path.join(out_dir, f"{stem}.arrow"))
    n = max(sum(dl_hist.values()), 1)
    rep = {"stem": stem, "rows": st["rows"], "units_loud": int(sum(dl_hist.values())),
           "same_bin": round(dl_hist[0] / n, 4), "diff_pm1": round((dl_hist[1] + dl_hist[-1]) / n, 4),
           "diff_gt1": round(1 - (dl_hist[0] + dl_hist[1] + dl_hist[-1]) / n, 6),
           "dL_hist": {str(k): v for k, v in sorted(dl_hist.items())},
           "hist_v1": hist_v1.tolist(), "hist_v2": hist_v2.tolist(), "sec": round(time.time() - t0, 1)}
    json.dump(rep, open(os.path.join(out_dir, f"{stem}.loudv2.json"), "w"), indent=1)
    if a.limit_lines is None:
        sp = os.path.join(out_dir, f"{stem}.stats.json")
        s = json.load(open(sp)); s["loud_version"] = 2
        json.dump(s, open(sp, "w"), indent=1)
    open(done, "w").write("ok\n")
    print(stem, {k: v for k, v in rep.items() if not k.startswith("hist")})


if __name__ == "__main__":
    main()
