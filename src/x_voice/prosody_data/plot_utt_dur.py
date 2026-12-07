# coding=utf-8
"""Merge stat_utt_dur.py shard outputs -> summary.json + two bar charts (mean utt duration, total hours)."""
import glob, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = sys.argv[1]
LANGS = ["zh", "en", "de", "es", "fr"]
agg = {l: {"n": 0, "sum_s": 0.0, "n_filt": 0, "sum_filt_s": 0.0, "shards": 0} for l in LANGS}
for p in glob.glob(os.path.join(O, "shards", "*.json")):
    d = json.load(open(p)); g = agg[d["lang"]]
    for k in ("n", "sum_s", "n_filt", "sum_filt_s"):
        g[k] += d[k]
    g["shards"] += 1
for l in LANGS:
    g = agg[l]; g["mean_s"] = g["sum_s"] / g["n"]; g["hours"] = g["sum_s"] / 3600
    g["mean_filt_s"] = g["sum_filt_s"] / g["n_filt"]; g["hours_filt"] = g["sum_filt_s"] / 3600
json.dump(agg, open(os.path.join(O, "summary.json"), "w"), indent=1)
for l in LANGS:
    print(l, agg[l])

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# categorical slots 1-5 of the dataviz default palette, fixed order (one colour per language, same in every chart)
COLORS = {"zh": "#2a78d6", "en": "#eb6834", "de": "#1baf7a", "es": "#eda100", "fr": "#e87ba4"}
plt.rcParams.update({"font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
def bar(key, ylabel, title, fmt, fname):
    v = [agg[l][key] for l in LANGS]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    b = ax.bar(LANGS, v, width=0.6, color=[COLORS[l] for l in LANGS], zorder=3)
    for r, x in zip(b, v):
        ax.text(r.get_x() + r.get_width() / 2, x, fmt(x), ha="center", va="bottom", color=INK, fontsize=12)
    ax.set_ylabel(ylabel); ax.set_title(title, color=INK, loc="left", fontsize=14)
    ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_ylim(0, max(v) * 1.13)
    fig.tight_layout(); fig.savefig(os.path.join(O, fname)); plt.close(fig)
bar("mean_s", "Mean duration (s)", "LEMAS: mean utterance duration per language", lambda x: f"{x:.2f}", "lemas_mean_utt_dur.png")
bar("hours", "Total duration (h)", "LEMAS: total duration per language", lambda x: f"{x:,.0f}", "lemas_total_hours.png")
