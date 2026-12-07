# coding=utf-8
"""
Step6 §3.3 gate: validate mms_align.py on LEMAS_t against LEMAS's own timestamps and the Step5 training arrow.

  make-lists : LEMAS_t metadata -> lists/lemas_t_<lang>.jsonl  ({"id","wav","text","lang","words"})
  compare    : reads the two alignment outputs and writes a report
      A) --units given     (LEMAS's own word list + LEMAS text path): per-word Δstart / Δend vs LEMAS jsonl
                           -> checks that our aligner implementation reproduces LEMAS
      B) --units partition (the benchmark path): per-unit start/end vs arrow u_start/u_end (units matched by
                           token range (t0, t1)), and D-bin / B-class / P / L recomputed with
                           infer_units.prompt_units_from_audio vs the arrow values
  Results are split by language and by native sample rate (Record/0911_1636 §6: non-16 kHz files showed a constant
  +0.055..0.078 s shift between LEMAS and our old implementation).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XV = os.path.dirname(HERE)
LEMAS_T = f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS_t_clsp"
LANGS = ["zh", "en", "de", "es", "fr"]


def make_lists(outdir):
    os.makedirs(outdir, exist_ok=True)
    for lang in LANGS:
        n = 0
        with open(os.path.join(outdir, f"lemas_t_{lang}.jsonl"), "w", encoding="utf-8") as fo:
            for fn in sorted(os.listdir(f"{LEMAS_T}/metadata/{lang}")):
                for line in open(f"{LEMAS_T}/metadata/{lang}/{fn}", encoding="utf-8"):
                    r = json.loads(line)
                    fo.write(json.dumps({"id": r["key"], "wav": f"{LEMAS_T}/speech/{lang}/{r['audio']}",
                                         "text": r["txt"], "lang": lang,
                                         "words": [w["word"] for w in r["align"]["words"]]}, ensure_ascii=False) + "\n")
                    n += 1
        print(lang, n)


def pct(a, qs=(50, 90, 99)):
    a = np.abs(np.asarray(a, float))
    if len(a) == 0:
        return {}
    d = {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs}
    d["max"] = round(float(a.max()), 4)
    d["n"] = int(len(a))
    return d


def signed(a):
    a = np.asarray(a, float)
    return {"median": round(float(np.median(a)), 4), "mean": round(float(a.mean()), 4)} if len(a) else {}


def load_meta():
    meta = {}
    for lang in LANGS:
        for fn in os.listdir(f"{LEMAS_T}/metadata/{lang}"):
            for line in open(f"{LEMAS_T}/metadata/{lang}/{fn}", encoding="utf-8"):
                r = json.loads(line)
                meta[r["key"]] = r
    return meta


def compare_given(path, meta):
    """A) word level."""
    by = collections.defaultdict(lambda: {"ds": [], "de": [], "n_utt": 0, "fail": 0})
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("ok"):
            by[(r["lang"], "fail")]["fail"] += 1
            continue
        lw = meta[r["id"]]["align"]["words"]
        key = (r["lang"], r["sr"])
        by[key]["n_utt"] += 1
        for w, l in zip(r["words"], lw):
            if w["unaligned"]:
                continue
            by[key]["ds"].append(w["start"] - l["start"])
            by[key]["de"].append(w["end"] - l["end"])
    rep = {}
    for (lang, sr), v in sorted(by.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        rep[f"{lang}/{sr}"] = {"n_utt": v["n_utt"], "fail": v["fail"], "abs_dstart": pct(v["ds"]), "abs_dend": pct(v["de"]),
                               "dstart": signed(v["ds"]), "dend": signed(v["de"])}
    return rep


def compare_partition(path, meta, arrow_root):
    """B) unit level + attribute level."""
    import pyarrow as pa
    sys.path.insert(0, os.path.join(XV, "prosody_data"))
    sys.path.insert(0, os.path.dirname(os.path.dirname(XV)))
    import infer_units as iu
    from x_voice.model.prosody import ProsodyConfig, quant_b, quant_d
    import librosa
    cfg = ProsodyConfig()
    arrow = {}
    for lang in LANGS:
        d = os.path.join(arrow_root, lang)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".arrow"):
                t = pa.ipc.open_stream(open(os.path.join(d, fn), "rb")).read_all().to_pylist()
                for row in t:
                    arrow[os.path.basename(row["audio_path"])] = row
    vocab = iu.load_vocab()
    toks = {}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    cnt = collections.defaultdict(collections.Counter)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        lang = r["lang"]
        c = cnt[lang]
        c["utt"] += 1
        if not r.get("ok"):
            c["align_fail"] += 1
            continue
        m = meta[r["id"]]
        row = arrow.get(os.path.basename(m["audio"]))
        if row is None:
            c["not_in_arrow"] += 1
            continue
        key = (lang, r["sr"])
        A = {(t0, t1): j for j, (t0, t1) in enumerate(zip(row["u_t0"], row["u_t1"]))}
        G = r["groups"]
        if len(G) != len(row["u_t0"]):
            c["unit_count_mismatch"] += 1
        c["units_ours"] += len(G)
        c["units_arrow"] += len(row["u_t0"])
        matched = []
        for gi, g in enumerate(G):
            j = A.get((g["t0"], g["t1"]))
            if j is None:
                c["unit_unmatched"] += 1
                continue
            if g["start"] is None:
                c["unit_unaligned"] += 1
                continue
            matched.append((gi, j))
            by[key]["ds"].append(g["start"] - row["u_start"][j])
            by[key]["de"].append(g["end"] - row["u_end"][j])
            by[key]["dD"].append((g["end"] - g["start"]) - row["D"][j])
        # B for consecutive matched units (both sides consecutive)
        for (g1, j1), (g2, j2) in zip(matched, matched[1:]):
            if g2 == g1 + 1 and j2 == j1 + 1 and row["B_mask"][j1]:
                by[key]["dB"].append((G[g2]["start"] - G[g1]["end"]) - row["B"][j1])
        # attributes: needs a time for every partition word
        if any(w["unaligned"] for w in r["words"]):
            c["attr_skip_unaligned"] += 1
            continue
        if lang not in toks:
            toks[lang] = iu.Tok(lang)
        wav, sr = librosa.load(row["audio_path"], sr=None)
        wt = [(w["start"], w["end"]) for w in r["words"]]
        try:
            pr = iu.prompt_units_from_audio(m["txt"], lang, toks[lang], vocab, wav, sr, wt)
        except Exception as e:
            c["attr_fail"] += 1
            continue
        for gi, j in matched:
            u, gv = pr["units"][gi], pr["given"][gi]
            K = u["t1"] - u["t0"]
            by[key]["D_bin"].append(int(quant_d(u["D"] / K, cfg) == quant_d(row["D"][j] / K, cfg)))
            if row["B_mask"][j] and gv["B"]:
                by[key]["B_cls"].append(int(quant_b(u["B"], cfg) == quant_b(row["B"][j], cfg)))
            if row["P_mask"][j] and gv["P"]:
                by[key]["P_eq"].append(int(u["P"] == row["P"][j]))
                by[key]["P_le1"].append(int(abs(u["P"] - row["P"][j]) <= 1))
            if row["L_mask"][j] and gv["L"]:
                by[key]["L_eq"].append(int(u["L"] == row["L"][j]))
                by[key]["L_le1"].append(int(abs(u["L"] - row["L"][j]) <= 1))
    rep = {"counts": {k: dict(v) for k, v in cnt.items()}, "by_lang_sr": {}}
    for (lang, sr), v in sorted(by.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        e = {}
        for k in ("ds", "de", "dD", "dB"):
            e["abs_" + k] = pct(v[k])
            e[k] = signed(v[k])
        for k in ("D_bin", "B_cls", "P_eq", "P_le1", "L_eq", "L_le1"):
            if v[k]:
                e[k] = {"rate": round(float(np.mean(v[k])), 4), "n": len(v[k])}
        rep["by_lang_sr"][f"{lang}/{sr}"] = e
    return rep


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-lists"); p.add_argument("--outdir", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--given", required=True)
    p.add_argument("--partition", required=True)
    p.add_argument("--arrow-root", default=f"{LEMAS_T}/xvoice_prosody")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "make-lists":
        make_lists(a.outdir)
        return
    meta = load_meta()
    rep = {"A_given_vs_lemas_words": compare_given(a.given, meta),
           "B_partition_vs_arrow": compare_partition(a.partition, meta, a.arrow_root)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
