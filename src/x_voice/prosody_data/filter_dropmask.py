# coding=utf-8
"""
1109: physically remove from an existing Step5 chunk arrow the utterances that the new prepare_prosody_data.py drops:
  - drop:no_pitch          no unit has P_mask=1 (<= 1 voiced frame in the whole utterance)
  - drop:empty_loud_unit   some unit has L_mask=0 (empty frame interval int(100*s) == int(100*e))
Checked in this order (= prepare_prosody_data.py). All other rows are copied unchanged, order preserved.

stats.json is updated to what the new prepare would write: kept / units / dtok_hist_10ms reduced, the two drop counters added,
the obsolete counters utt_no_pitch / units_no_loud removed (their old values are kept in <stem>.dropmask.json), dropmask_version=1.

Usage:
  python filter_dropmask.py --lang zh --shard zh000 --chunk 0                 # in place (tmp + os.replace), writes <stem>.dropmask.done
  python filter_dropmask.py --lang zh --shard zh000 --chunk 0 --out-dir X     # smoke: write the filtered arrow elsewhere
"""
import argparse
import json
import os
import shutil
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrow-root", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS/xvoice_prosody")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--out-dir", default=None, help="default: in place under arrow-root/<lang>")
    a = ap.parse_args()
    from datasets import Dataset
    from datasets.arrow_writer import ArrowWriter

    stem = f"{a.shard}_c{a.chunk:03d}"
    src_dir = os.path.join(a.arrow_root, a.lang)
    out_dir = a.out_dir or src_dir
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, f"{stem}.dropmask.done")
    if os.path.exists(done):
        print("already done", stem); return
    t0 = time.time()
    sp_src = os.path.join(src_dir, f"{stem}.stats.json")
    st = json.load(open(sp_src))
    assert st.get("loud_version") == 2 and "dropmask_version" not in st, f"{stem}: unexpected stats {st.get('loud_version')}"

    ds = Dataset.from_file(os.path.join(src_dir, f"{stem}.arrow"))
    n_src = len(ds)
    assert n_src == st["kept"], f"{stem}: arrow rows {n_src} != stats kept {st['kept']}"
    cnt = {"drop:no_pitch": 0, "drop:empty_loud_unit": 0}
    units_dropped = 0
    l0_units = 0  # all L_mask==0 units in the source, must equal stats units_no_loud
    dtok = np.zeros(len(st["dtok_hist_10ms"]), np.int64)
    kept = 0
    tmp = os.path.join(out_dir, f"{stem}.arrow.dropmask.tmp")
    with ArrowWriter(path=tmp) as writer:
        for batch in ds.iter(batch_size=2000):
            keep = []
            for r in range(len(batch["audio_path"])):
                pm, lm = batch["P_mask"][r], batch["L_mask"][r]
                l0_units += lm.count(0)
                reason = "drop:no_pitch" if not any(pm) else ("drop:empty_loud_unit" if 0 in lm else None)
                if reason is None:
                    keep.append(r); continue
                cnt[reason] += 1
                units_dropped += len(batch["u_t0"][r])
                for t_0, t_1, dd in zip(batch["u_t0"][r], batch["u_t1"][r], batch["D"][r]):  # same binning as prepare
                    dtok[min(int(dd / max(t_1 - t_0, 1) / 0.01), len(dtok) - 1)] += 1
            if keep:
                writer.write_batch({k: [batch[k][r] for r in keep] for k in batch})
                kept += len(keep)
        writer.finalize()
    assert kept + sum(cnt.values()) == n_src
    chk = Dataset.from_file(tmp)
    assert len(chk) == kept and chk.column_names == ds.column_names, f"{stem}: tmp check failed"
    assert not any(not any(m) for m in chk["P_mask"]) and not any(0 in m for m in chk["L_mask"])
    del chk
    os.replace(tmp, os.path.join(out_dir, f"{stem}.arrow"))

    old = {k: st.get(k) for k in ("kept", "units", "utt_no_pitch", "units_no_loud")}
    assert cnt["drop:no_pitch"] == st.get("utt_no_pitch", 0), f"{stem}: no_pitch {cnt['drop:no_pitch']} != utt_no_pitch {st.get('utt_no_pitch')}"
    assert l0_units == st.get("units_no_loud", 0), f"{stem}: L_mask=0 units {l0_units} != units_no_loud {st.get('units_no_loud')}"
    new = dict(st)
    new.pop("utt_no_pitch", None); new.pop("units_no_loud", None)
    new["kept"] = kept
    new["units"] = st["units"] - units_dropped
    new["dtok_hist_10ms"] = (np.asarray(st["dtok_hist_10ms"], np.int64) - dtok).tolist()
    assert min(new["dtok_hist_10ms"]) >= 0
    new.update(cnt)
    new["dropmask_version"] = 1
    rep = {"stem": stem, "rows_before": n_src, "rows_after": kept, **cnt, "units_dropped": units_dropped,
           "old_stats": old, "sec": round(time.time() - t0, 1)}
    json.dump(rep, open(os.path.join(out_dir, f"{stem}.dropmask.json"), "w"), indent=1)
    sp_out = os.path.join(out_dir, f"{stem}.stats.json")
    json.dump(new, open(sp_out + ".tmp", "w"), indent=1)
    os.replace(sp_out + ".tmp", sp_out)
    open(done, "w").write("ok\n")
    print(stem, rep)


if __name__ == "__main__":
    main()
