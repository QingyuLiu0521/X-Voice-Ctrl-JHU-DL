# coding=utf-8
"""
Step5 §2.6: word-level Duration / Boundary distribution over full LEMAS (used to set the bins).

Definitions (Step5_train.md §2.5):
  D_j = e_j - s_j
  B_j = s_{j+1} - e_j   (last word not counted; negatives tallied separately, then clipped to 0)
  leading silence = s_0, trailing silence = dur - e_last (both just for reference)
Sentences are filtered with X-Voice's 0.3-30 s duration rule (model/dataset.py:140).
Note: these are word-level stats over LEMAS's align.words. The per-token D (D_j/K_j) needs IPA token counts and comes in step 2.

Usage:
  shard mode: python stat_dur_boundary.py --shard <meta.jsonl> --out <dir>      -> <dir>/<lang>/<shard>.npz
  merge mode: python stat_dur_boundary.py --merge <dir>                         -> <dir>/summary.json + figures
"""
import argparse
import glob
import json
import os

import numpy as np

STEP = 0.01                     # 10 ms
D_MAX, B_MAX, S_MAX = 5.0, 3.0, 3.0
D_EDGES = np.arange(0, D_MAX + STEP / 2, STEP)
B_EDGES = np.arange(0, B_MAX + STEP / 2, STEP)
S_EDGES = np.arange(0, S_MAX + STEP / 2, STEP)


def hist(x, edges):
    h, _ = np.histogram(np.clip(x, 0, edges[-1] - 1e-9), bins=edges)  # values above the cap go into the last bin
    return h.astype(np.int64)


def run_shard(path, out):
    lang = os.path.basename(os.path.dirname(path))
    D, B, LEAD, TAIL = [], [], [], []
    n_utt = n_skip_dur = n_neg = n_zero = n_words = n_onew = 0
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if not (0.3 <= d["dur"] <= 30):
                n_skip_dur += 1
                continue
            W = d["align"]["words"]
            if not W:
                continue
            n_utt += 1
            n_words += len(W)
            n_onew += len(W) == 1
            s = np.array([w["start"] for w in W]); e = np.array([w["end"] for w in W])
            D.append(e - s)
            if len(W) > 1:
                g = s[1:] - e[:-1]
                n_neg += int((g < 0).sum()); n_zero += int((g == 0).sum())
                B.append(np.maximum(g, 0))
            LEAD.append(s[0]); TAIL.append(d["dur"] - e[-1])
    D = np.concatenate(D) if D else np.zeros(0); B = np.concatenate(B) if B else np.zeros(0)
    os.makedirs(os.path.join(out, lang), exist_ok=True)
    np.savez(os.path.join(out, lang, os.path.basename(path).replace(".jsonl", ".npz")),
             d_hist=hist(D, D_EDGES), b_hist=hist(B, B_EDGES),
             lead_hist=hist(np.array(LEAD), S_EDGES), tail_hist=hist(np.maximum(np.array(TAIL), 0), S_EDGES),
             counts=np.array([n_utt, n_skip_dur, n_words, n_onew, n_neg, n_zero, int((np.array(TAIL) < 0).sum())]))
    print(lang, os.path.basename(path), "utts", n_utt, "words", n_words, "neg_gaps", n_neg)


def pct(h, edges, qs):
    c = np.cumsum(h) / max(h.sum(), 1)
    return {f"p{q * 100:g}": round(float(edges[1:][np.searchsorted(c, q)]), 3) for q in qs}


def run_merge(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    langs = sorted(d for d in os.listdir(out) if glob.glob(os.path.join(out, d, "*.npz")))
    agg, summ = {}, {}
    keys = ["n_utt", "n_skip_dur", "n_words", "n_one_word_utt", "n_neg_gap", "n_zero_gap", "n_neg_tail"]
    for l in langs:
        fs = sorted(glob.glob(os.path.join(out, l, "*.npz")))
        z = [np.load(f) for f in fs]
        a = {k: sum(x[k] for x in z) for k in ["d_hist", "b_hist", "lead_hist", "tail_hist", "counts"]}
        agg[l] = a
        c = dict(zip(keys, map(int, a["counts"])))
        c["n_shards"] = len(fs)
        qs = [0.01, 0.05, 0.5, 0.9, 0.95, 0.99, 0.999]
        c["D_s"] = pct(a["d_hist"], D_EDGES, qs)
        c["B_s"] = pct(a["b_hist"], B_EDGES, qs)
        c["B_zero_frac"] = round(float(a["b_hist"][0] / max(a["b_hist"].sum(), 1)), 4)
        c["B_class_frac(<10ms,<50,<150,<300,>=300)"] = [
            round(float(a["b_hist"][lo:hi].sum() / max(a["b_hist"].sum(), 1)), 4)
            for lo, hi in [(0, 1), (1, 5), (5, 15), (15, 30), (30, len(B_EDGES))]]
        c["lead_s"] = pct(a["lead_hist"], S_EDGES, [0.5, 0.9])
        c["tail_s"] = pct(a["tail_hist"], S_EDGES, [0.5, 0.9])
        summ[l] = c
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))

    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    for l in langs:
        a = agg[l]
        for k, (axx, edges, lab) in enumerate([(ax[0, 0], D_EDGES, "D (word duration)"), (ax[0, 1], B_EDGES, "B (pause after word)")]):
            h = a["d_hist" if k == 0 else "b_hist"]
            axx.plot(edges[:-1], h / h.sum(), label=l, lw=1)
            axx.set_title(f"{lab}, 10 ms bins, last bin = overflow"); axx.set_xlabel("s")
        h = a["b_hist"][1:]
        ax[1, 0].semilogy(B_EDGES[1:-1], h / a["b_hist"].sum(), label=l, lw=1)
        ax[1, 0].set_title("B excluding the 0 bin (log y)"); ax[1, 0].set_xlabel("s")
        c = np.cumsum(a["d_hist"]) / a["d_hist"].sum()
        ax[1, 1].plot(D_EDGES[1:], c, label=l, lw=1)
        ax[1, 1].set_title("D CDF"); ax[1, 1].set_xlabel("s")
    for axx in ax.ravel():
        axx.legend(); axx.grid(alpha=0.3)
    ax[0, 0].set_xlim(0, 2); ax[0, 1].set_xlim(0, 1.5); ax[1, 0].set_xlim(0, 3); ax[1, 1].set_xlim(0, 2)
    for x in (0.05, 0.15, 0.3):
        ax[0, 1].axvline(x, color="gray", ls=":"); ax[1, 0].axvline(x, color="gray", ls=":")
    fig.tight_layout(); fig.savefig(os.path.join(out, "dur_boundary_hist.png"), dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard"); ap.add_argument("--out"); ap.add_argument("--merge")
    a = ap.parse_args()
    if a.merge:
        run_merge(a.merge)
    else:
        run_shard(a.shard, a.out)
