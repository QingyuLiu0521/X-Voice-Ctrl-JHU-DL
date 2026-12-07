# coding=utf-8
"""Exact per-shard count of WordVoice boundary classes on LEMAS (same filter as stat_dur_boundary.py: 0.3-30 s utts,
gaps between consecutive words only, negatives clipped to 0). Rule = WordVoice get_dsp.py:107-120 (round(gap, 2), <=).
python stat_boundary_class.py --shard <meta.jsonl> --out <dir>  -> <dir>/<lang>_<shard>.json"""
import argparse, json, os
EDGES = (0.0, 0.05, 0.18, 0.40)
ap = argparse.ArgumentParser(); ap.add_argument("--shard"); ap.add_argument("--out"); a = ap.parse_args()
lang = os.path.basename(os.path.dirname(a.shard)); name = os.path.basename(a.shard)[:-6]
cnt = [0] * (len(EDGES) + 1)
with open(a.shard, encoding="utf-8", buffering=1 << 22) as f:
    for line in f:
        d = json.loads(line)
        if not (0.3 <= d["dur"] <= 30):
            continue
        W = d["align"]["words"]
        for w0, w1 in zip(W[:-1], W[1:]):
            g = round(max(w1["start"] - w0["end"], 0.0), 2)
            for i, e in enumerate(EDGES):
                if g <= e:
                    cnt[i] += 1; break
            else:
                cnt[-1] += 1
json.dump({"lang": lang, "shard": name, "counts": cnt}, open(os.path.join(a.out, f"{lang}_{name}.json"), "w"))
print(lang, name, cnt)
