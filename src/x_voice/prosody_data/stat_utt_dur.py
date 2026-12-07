# coding=utf-8
"""LEMAS utterance-duration stats (for group-meeting plots).
shard mode: python stat_utt_dur.py --shard <meta.jsonl> --out <dir>  -> <dir>/shards/<lang>_<shard>.json
Only the top-level "dur" field is read (regex, no full json parse). Records both raw and X-Voice-filtered (0.3-30 s) numbers
and a 0.1 s histogram (0-60 s, last bin = overflow)."""
import argparse, json, os, re
DUR = re.compile(r'"dur":\s*([0-9.eE+-]+)')
ap = argparse.ArgumentParser(); ap.add_argument("--shard"); ap.add_argument("--out"); a = ap.parse_args()
lang = os.path.basename(os.path.dirname(a.shard)); name = os.path.basename(a.shard)[:-6]
n = nf = 0; s = sf = 0.0; hist = [0] * 601
with open(a.shard, encoding="utf-8", buffering=1 << 22) as f:
    for line in f:
        m = DUR.search(line, 0, 300)
        if m is None:
            m = DUR.search(line)
        d = float(m.group(1)); n += 1; s += d
        hist[min(int(d * 10), 600)] += 1
        if 0.3 <= d <= 30:
            nf += 1; sf += d
json.dump({"lang": lang, "shard": name, "n": n, "sum_s": s, "n_filt": nf, "sum_filt_s": sf, "hist_0.1s": hist},
          open(os.path.join(a.out, "shards", f"{lang}_{name}.json"), "w"))
print(lang, name, n, round(s / 3600, 1), "h")
