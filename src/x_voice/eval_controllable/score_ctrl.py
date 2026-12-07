# coding=utf-8
"""
Step6 §8.1: control-precision metrics.

For a system's generated speech (re-aligned with mms_align.py and re-extracted with extract_attrs.py), compare the
realized unit values with the GT values on a fixed set of (utterance, unit, attribute) positions taken from a spec:
  --positions full   : every position given in spec_full   (all units; B except the last gen unit; P/L where GT mask=1)
  --positions sparse : the positions given in spec_sparse
Systems that received no attributes (X-Voice, Ours-Free, GT, Vocoder-Recon) are scored on the same positions.

Metrics (continuous values, Step6 §8.1):
  Dur-MAE  ms        |D̂_s - D_s|; units with GT D_s/K >= 0.49 s (top D bin, the model cannot be told "longer")
                     are reported separately as D_overflow
  Pit-MAE  semitone  |12 log2(P̂_hz / P_hz)|; if the generated utterance has no pitch (<=1 voiced frame) the position
                     counts as P_missing instead
  Loud-MAE dB        |L̂_db - L_db|; generated unit with 0 loudness frames -> L_missing
  Bnd-ER   %         B class (b0..b4) differs
  auxiliary: D_bin / P / L bin exact-match rates, |ΔB| ms
Positions whose generated utterance failed alignment/extraction (or whose unit layout differs) count as gen_fail.
Optional --wer-file (jsonl {"id","wer"}) + --wer-max drops utterances above the threshold (reported as wer_dropped).
"""
from __future__ import annotations

import argparse
import collections
import json
import math

import numpy as np

KEYS = ("D", "B", "P", "L")
D_CAP = 0.49


def agg(v):
    v = np.asarray(v, float)
    return {"mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4), "n": int(len(v))} if len(v) else {"n": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wer-file", default=None)
    ap.add_argument("--wer-max", type=float, default=None)
    a = ap.parse_args()
    gt = {json.loads(l)["id"]: json.loads(l) for l in open(a.gt, encoding="utf-8")}
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(a.gen, encoding="utf-8")}
    spec = json.load(open(a.spec))
    wer = {}
    if a.wer_file:
        wer = {json.loads(l)["id"]: json.loads(l)["wer"] for l in open(a.wer_file, encoding="utf-8")}
    R = collections.defaultdict(lambda: collections.defaultdict(list))
    C = collections.defaultdict(collections.Counter)
    for uid, sp in spec["items"].items():
        lang = uid.split("/")[0]
        g, h = gt[uid], gen.get(uid)
        pos = [(j, k) for j, gg in enumerate(sp["gen_given"]) for k in KEYS if gg[k]]
        for L_ in (lang, "all"):
            C[L_]["utts"] += 1
            C[L_]["positions"] += len(pos)
        if a.wer_max is not None and wer.get(uid, 0.0) > a.wer_max:
            for L_ in (lang, "all"):
                C[L_]["wer_dropped_utts"] += 1
            continue
        ok = h is not None and h.get("ok") and len(h["units"]) == len(g["units"]) and all(
            (x["t0"], x["t1"]) == (y["t0"], y["t1"]) for x, y in zip(h["units"], g["units"]))
        for j, k in pos:
            for L_ in (lang, "all"):
                if not ok:
                    C[L_][f"{k}_gen_fail"] += 1
                    continue
                y, yh = g["units"][j], h["units"][j]
                if k == "D":
                    K = y["t1"] - y["t0"]
                    err = abs(yh["D_s"] - y["D_s"]) * 1000
                    if y["D_s"] / K >= D_CAP:
                        R[L_]["D_overflow_ms"].append(err)
                    else:
                        R[L_]["Dur_MAE_ms"].append(err)
                    R[L_]["D_bin_eq"].append(int(yh["D_bin"] == y["D_bin"]))
                elif k == "B":
                    R[L_]["Bnd_ER"].append(int(yh["B_cls"] != y["B_cls"]))
                    R[L_]["B_abs_ms"].append(abs(yh["B_s"] - y["B_s"]) * 1000)
                elif k == "P":
                    if not h["voiced"] or yh["P_hz"] is None or not y["P_hz"]:
                        C[L_]["P_missing"] += 1
                    else:
                        R[L_]["Pit_MAE_st"].append(abs(12 * math.log2(yh["P_hz"] / y["P_hz"])))
                        R[L_]["P_bin_eq"].append(int(yh["P"] == y["P"]))
                elif k == "L":
                    if not yh["L_mask"]:
                        C[L_]["L_missing"] += 1
                    else:
                        R[L_]["Loud_MAE_dB"].append(abs(yh["L_db"] - y["L_db"]))
                        R[L_]["L_bin_eq"].append(int(yh["L"] == y["L"]))
    out = {"system": a.system, "spec": a.spec, "wer_max": a.wer_max, "by_lang": {}}
    for L_ in sorted(C, key=lambda x: (x == "all", x)):
        e = {"counts": dict(C[L_])}
        for m, v in R[L_].items():
            e[m] = agg(v)
            if m in ("Bnd_ER", "D_bin_eq", "P_bin_eq", "L_bin_eq"):
                e[m]["mean"] = round(e[m]["mean"] * 100, 2)  # percent
        out["by_lang"][L_] = e
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    s = out["by_lang"].get("all", {})
    print(a.system, {m: s.get(m, {}).get("mean") for m in ("Dur_MAE_ms", "Pit_MAE_st", "Loud_MAE_dB", "Bnd_ER")})


if __name__ == "__main__":
    main()
