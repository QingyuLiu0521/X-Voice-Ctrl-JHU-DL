# coding=utf-8
"""Per-language Boundary (B = start_{i+1} - end_i, last word excluded, negatives clipped to 0) plots for the report.
Source: stat_dur_boundary.py npz b_hist (10 ms bins, 0-3 s, last bin = overflow; all LEMAS 0.3-30 s utts).
Fig 1: histogram (20 ms bins for display; LEMAS timestamps ~20 ms resolution), WordVoice class edges dotted.
Fig 2: share of each WordVoice class b0-b4 per language, exact counts from stat_boundary_class.py."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANGS = ["zh", "en", "de", "es", "fr"]
COLORS = {"zh": "#2a78d6", "en": "#eb6834", "de": "#1baf7a", "es": "#eda100", "fr": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
EDGES_MS = [50, 180, 400]                          # WordVoice edges (b0 = gap 0 sits at the axis)
CLASSES = ["b0\n= 0", "b1\n≤ 50", "b2\n50–180", "b3\n180–400", "b4\n> 400"]
EXACT = f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/boundary_wv_class"
SRC = f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/dur_boundary"
OUT = os.path.join(os.environ.get('XVOICE_OUTPUT_DIR', 'outputs'), 'figures')
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

H = {l: sum(np.load(p)["b_hist"] for p in glob.glob(f"{SRC}/{l}/*.npz")) for l in LANGS}
meta = {}
for l in LANGS:
    h = H[l]; c = np.cumsum(h) / h.sum()
    cnt = np.sum([json.load(open(p))["counts"] for p in glob.glob(f"{EXACT}/{l}_*.json")], axis=0)
    share = cnt / cnt.sum()
    meta[l] = {"n": int(h.sum()), "n_exact": int(cnt.sum()), "p50_ms": int(np.searchsorted(c, 0.5)) * 10, "p90_ms": int(np.searchsorted(c, 0.9)) * 10,
               "class_share": dict(zip(["b0", "b1", "b2", "b3", "b4"], [round(float(s), 4) for s in share]))}

# Fig 1: histograms
fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), dpi=200, sharey=True)
for ax, l in zip(axes, LANGS):
    h = H[l]; h2 = h[: len(h) // 2 * 2].reshape(-1, 2).sum(1); p = h2 / h.sum() * 100
    x = np.arange(len(h2)) * 20; k = 1000 // 20
    ax.bar(x[:k], p[:k], width=17, align="edge", color=COLORS[l], zorder=3)
    for e in EDGES_MS:
        ax.axvline(e, color=INK2, lw=1, ls=":", zorder=4)
    for lab, xc in zip(["b1", "b2", "b3", "b4"], [25, 115, 290, 700]):
        ax.text(xc, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2, fontsize=9.5)
    m = meta[l]
    ax.text(0.97, 0.95, f"median {m['p50_ms']} ms\np90 {m['p90_ms']} ms\n{m['n']/1e6:.1f}M gaps",
            transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_title(l, color=INK, fontsize=14, pad=16); ax.set_xlim(0, 1000); ax.set_xlabel("pause after word (ms)")
    ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("share (%)")
fig.suptitle("Word-level boundary B = start(next word) − end(word)  (20 ms bins; dotted = WordVoice class edges 50 / 180 / 400 ms)",
             color=INK, fontsize=14, x=0.01, ha="left")
fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(OUT, "boundary_per_lang.png")); plt.close(fig)

# Fig 2: class shares, grouped by class, one bar per language
fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
w = 0.16
for i, l in enumerate(LANGS):
    v = [meta[l]["class_share"][c] * 100 for c in ["b0", "b1", "b2", "b3", "b4"]]
    ax.bar(np.arange(5) + (i - 2) * w, v, width=w * 0.88, color=COLORS[l], label=l, zorder=3)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(CLASSES)
ax.set_ylabel("share of gaps (%)"); ax.set_xlabel("boundary class (ms, WordVoice)")
ax.set_title("Boundary class distribution per language", color=INK, loc="left", fontsize=14)
ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_ylim(0, 60); ax.legend(frameon=False, ncol=5, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "boundary_class_share.png")); plt.close(fig)

json.dump(meta, open(f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/boundary_per_lang_summary.json", "w"), indent=1)
for l in LANGS: print(l, meta[l])
