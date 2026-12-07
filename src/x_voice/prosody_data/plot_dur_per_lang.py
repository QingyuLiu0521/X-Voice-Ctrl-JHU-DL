# coding=utf-8
"""Per-language (small multiples) histograms of word-level and token-level duration, for the group-meeting report.
word-level : stat_dur_boundary.py npz d_hist (10 ms bins, all LEMAS, 0.3-30 s utts); re-binned to 20 ms because LEMAS
             timestamps have ~20 ms resolution (10 ms bins give a sawtooth).
token-level: prepare_prosody_data.py stats.json dtok_hist_10ms (D_word / K_tokens, 10 ms bins, last bin = overflow);
             full-run chunks where available, otherwise the 5000-utt-per-chunk sample run."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANGS = ["zh", "en", "de", "es", "fr"]
COLORS = {"zh": "#2a78d6", "en": "#eb6834", "de": "#1baf7a", "es": "#eda100", "fr": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WORD_DIR = f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/dur_boundary"
FULL_DIR = f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS/xvoice_prosody"
SAMPLE_DIR = f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/dtok_sample"
OUT = os.path.join(os.environ.get('XVOICE_OUTPUT_DIR', 'outputs'), 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def pct(h, step, q):  # percentile from a histogram: lower edge of the bin where the CDF reaches q (same convention as the earlier tables)
    c = np.cumsum(h) / h.sum()
    return np.searchsorted(c, q) * step


def word_hist(l):
    h = sum(np.load(p)["d_hist"] for p in glob.glob(f"{WORD_DIR}/{l}/*.npz"))
    return h[: len(h) // 2 * 2].reshape(-1, 2).sum(1), 0.02, "all LEMAS", h, 0.01  # percentiles on the raw 10 ms bins


def tok_hist(l):
    fs = glob.glob(f"{FULL_DIR}/{l}/*.stats.json")
    src = "full run"
    if not fs:
        fs, src = glob.glob(f"{SAMPLE_DIR}/{l}/*.stats.json"), "sample"
    h = sum(np.array(json.load(open(p))["dtok_hist_10ms"]) for p in fs)
    return h, 0.01, src, h, 0.01


def panel(get, xmax_ms, title, xlabel, fname, mark_ms=None, info=None):
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), dpi=200, sharey=True)
    meta = {}
    for ax, l in zip(axes, LANGS):
        h, step, src, hq, stepq = get(l)
        n = int(h.sum()); p = h / n
        x = np.arange(len(h)) * step * 1000
        k = int(xmax_ms / (step * 1000))
        ax.bar(x[:k], p[:k] * 100, width=step * 1000 * 0.85, align="edge", color=COLORS[l], zorder=3)
        p50, p99, p999 = (pct(hq, stepq, q) * 1000 for q in (0.5, 0.99, 0.999))
        ax.axvline(p50, color=INK, lw=1, ls="--", zorder=4)
        ax.axvline(p999, color=INK2, lw=1, ls=":", zorder=4)
        if mark_ms is not None:
            ax.axvspan(mark_ms, xmax_ms, color=GRID, alpha=0.6, zorder=1)
        ax.set_title(l, color=INK, fontsize=14)
        ax.text(0.97, 0.95, f"median {p50:.0f} ms\np99.9 {p999:.0f} ms\n{n/1e6:.1f}M words" + (" (sample)" if src == "sample" else ""),
                transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=10.5)
        ax.set_xlim(0, xmax_ms); ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        meta[l] = {"n": n, "p50_ms": p50, "p99_ms": p99, "p99.9_ms": p999, "source": src}
    axes[0].set_ylabel("share (%)")
    fig.suptitle(title, color=INK, fontsize=14, x=0.01, ha="left")
    fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(OUT, fname)); plt.close(fig)
    return meta


m1 = panel(word_hist, 1000, "Word-level duration (20 ms bins; dashed = median, dotted = p99.9)",
           "word duration (ms)", "word_dur_per_lang.png")
m2 = panel(tok_hist, 300, "Token-level duration = word duration / #IPA tokens, one value per word (10 ms bins; dashed = median, dotted = p99.9)",
           "token duration (ms)", "token_dur_per_lang.png")
json.dump({"word": m1, "token": m2}, open(f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/dur_per_lang_summary.json", "w"), indent=1)
print({k: {l: (v["p50_ms"], v["p99.9_ms"], v["n"]) for l, v in m.items()} for k, m in {"word": m1, "token": m2}.items()})
