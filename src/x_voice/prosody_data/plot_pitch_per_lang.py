# coding=utf-8
"""Per-language histogram of word-level pitch ids (CtrlSpeech f0_to_coarse, 0-127) for the group-meeting report.
Source: Step4 prosody arrows (P, P_mask). Full-run chunks when available (first MAX_CHUNKS), otherwise the sample run."""
import glob, json, os
import numpy as np
from datasets import Dataset
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANGS = ["zh", "en", "de", "es", "fr"]
COLORS = {"zh": "#2a78d6", "en": "#eb6834", "de": "#1baf7a", "es": "#eda100", "fr": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FULL, SAMPLE = f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS/xvoice_prosody", f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/dtok_sample"
OUT = os.path.join(os.environ.get('XVOICE_OUTPUT_DIR', 'outputs'), 'figures')
MAX_CHUNKS = 3
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

def hz2id(f):  # = Extract/utils.py f0_to_coarse for 65 <= f <= 650 (before rint)
    m = lambda x: 1127 * np.log(1 + x / 700)
    return (m(f) - m(65.0)) * 126 / (m(650.0) - m(65.0)) + 1

meta = {}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), dpi=200, sharey=True)
for ax, l in zip(axes, LANGS):
    fs = sorted(glob.glob(f"{FULL}/{l}/*.arrow"))[:MAX_CHUNKS]; src = "full run"
    if not fs:
        fs, src = sorted(glob.glob(f"{SAMPLE}/{l}/*.arrow")), "sample"
    h = np.zeros(128, np.int64); n_w = n_m = n_utt = n_utt_nop = 0
    for p in fs:
        d = Dataset.from_file(p).select_columns(["P", "P_mask"])
        for P, M in zip(d["P"], d["P_mask"]):
            P = np.asarray(P); M = np.asarray(M, bool)
            n_utt += 1; n_utt_nop += not M.any(); n_w += len(P); n_m += (~M).sum()
            h += np.bincount(P[M], minlength=128)[:128]
    c = np.cumsum(h) / h.sum(); p50 = int(np.searchsorted(c, 0.5))
    p1, p99 = int(np.searchsorted(c, 0.01)), int(np.searchsorted(c, 0.99))
    ax.bar(np.arange(128), h / h.sum() * 100, width=0.85, color=COLORS[l], zorder=3)
    ax.axvline(p50, color=INK, lw=1, ls="--", zorder=4)
    ax.text(0.97, 0.95, f"median id {p50}\n{h.sum()/1e6:.1f}M words" + (" (sample)" if src == "sample" else ""),
            transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=10.5)
    ax.set_xlim(0, 100); ax.set_xlabel("word pitch id")
    top = ax.secondary_xaxis("top", functions=(lambda i: i, lambda i: i))
    hz = [80, 150, 250, 400]; top.set_xticks([hz2id(f) for f in hz]); top.set_xticklabels([f"{f}" for f in hz], fontsize=9)
    top.tick_params(colors=INK2)
    ax.set_title(f"{l}   (top axis: Hz)", color=INK, fontsize=13, pad=8)
    ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
    for s in ("right",): ax.spines[s].set_visible(False)
    meta[l] = {"source": src, "chunks": len(fs), "n_utt": n_utt, "n_words": int(n_w), "words_masked": int(n_m),
               "utts_no_pitch": n_utt_nop, "p1_id": p1, "p50_id": p50, "p99_id": p99}
axes[0].set_ylabel("share (%)")
fig.suptitle("Word-level pitch id (DIO+StoneMask → log-PCHIP → medfilt3 + SG15 → mean over core 80% → mel-scale 128 bins, 65–650 Hz)",
             color=INK, fontsize=13.5, x=0.01, ha="left")
fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(OUT, "pitch_per_lang.png")); plt.close(fig)
json.dump(meta, open(f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/pitch_per_lang_summary.json", "w"), indent=1)
for l in LANGS: print(l, meta[l])
print({f: round(float(hz2id(f)), 1) for f in [65, 80, 100, 150, 200, 250, 300, 400, 650]})
