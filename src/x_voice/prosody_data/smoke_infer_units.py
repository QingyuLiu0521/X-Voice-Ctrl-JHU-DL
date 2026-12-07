# coding=utf-8
"""
CPU smoke test for infer_units.py (Step5 §5).
  S1 token ranges: for training rows, infer_units.partition(txt) must give the same unit token ranges (u_t0/u_t1)
     as the arrow (differences are expected only where training merged units via a shared LEMAS word).
  S2 prompt extraction: prompt_units_from_audio(wav, LEMAS word times) must reproduce the arrow's D/B/P/L
     (only rows where original words == LEMAS words 1:1, so the caller-side word times are exact).
  S3 fused-word combination (en "at a") + build_sequence offsets + build_inference_prosody expansion.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import infer_units as iu  # noqa: E402
import align_units as au  # noqa: E402


def rows(arrow, n):
    import pyarrow as pa
    out = []
    for b in pa.ipc.open_stream(arrow):
        out += b.to_pylist()
        if len(out) >= n:
            break
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS")
    ap.add_argument("--items", default="en:en000:0,de:de000:0,fr:fr000:0,es:es000:0,zh:zh000:0")
    ap.add_argument("--diff-all", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-audio", type=int, default=20)
    a = ap.parse_args()
    vocab = iu.load_vocab()
    for item in a.items.split(","):
        lang, shard, ch = item.split(":")
        R = rows(f"{a.root}/xvoice_prosody/{lang}/{shard}_c{int(ch):03d}.arrow", a.n)
        meta = {}
        with open(f"{a.root}/metadata/{lang}/{shard}.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                d = json.loads(line); meta[os.path.join(a.root, "speech", lang, d["audio"])] = d
                if len(meta) >= a.n * 2:
                    break
        tok = iu.Tok(lang)
        same = diff = fail = 0; ex_diff = []
        aud_ok = aud_n = 0; aud_bad = []
        for r in R:
            d = meta.get(r["audio_path"])
            if d is None:
                continue
            try:
                ipa, words, groups = iu.partition(d["txt"], lang, tok, vocab)
            except (ValueError, AssertionError):
                fail += 1; continue
            assert ipa == r["text"], "IPA differs from the arrow"
            rg = [(g["t0"], g["t1"]) for g in groups]
            if rg == list(zip(r["u_t0"], r["u_t1"])):
                same += 1
            else:
                diff += 1
                if len(ex_diff) < 3:
                    A, Bt = rg, list(zip(r["u_t0"], r["u_t1"]))
                    j = next((i for i in range(min(len(A), len(Bt))) if A[i] != Bt[i]), min(len(A), len(Bt)))
                    ex_diff.append((d["txt"], "first diff at unit", j, "infer", A[j:j + 3], "train", Bt[j:j + 3], [w for w in words]))
                continue
            # S2: rows whose original words match LEMAS words 1:1
            W = d["align"]["words"]
            if aud_n < a.n_audio and len(W) == len(words) and all(au.norm(w["word"]) == au.norm(x) for w, x in zip(W, words)):
                import librosa
                wav, sr = librosa.load(r["audio_path"], sr=None)
                p = iu.prompt_units_from_audio(d["txt"], lang, tok, vocab, wav, sr, [(w["start"], w["end"]) for w in W])
                aud_n += 1
                ok = all(abs(u["D"] - D) < 1e-6 and abs(u["B"] - B) < 1e-6 and (not g["P"] or u["P"] == P) and u["L"] == L
                         for u, g, D, B, P, L in zip(p["units"], p["given"], r["D"], r["B"], r["P"], r["L"]))
                ok = ok and [g["P"] for g in p["given"]] == r["P_mask"] and [g["L"] for g in p["given"]] == r["L_mask"]
                aud_ok += ok
                if not ok and len(aud_bad) < 2:
                    bad = [(j, k, u[k], r[k][j]) for j, u in enumerate(p["units"]) for k in ("D", "B", "P", "L") if abs(u[k] - r[k][j]) > 1e-6]
                    bad += [("mask", [g["P"] for g in p["given"]] != r["P_mask"], [g["L"] for g in p["given"]] != r["L_mask"])]
                    aud_bad.append((d["txt"][:60], len(p["units"]), bad[:6]))
        print(f"[S1] {lang}: same token ranges {same}/{same + diff} (fail {fail})")
        for x in ex_diff:
            print("     diff:", x)
        print(f"[S2] {lang}: prompt extraction == arrow {aud_ok}/{aud_n}")
        for x in aud_bad:
            print("     bad:", x)

    # S3
    import torch
    from x_voice.model.prosody import ProsodyConfig, build_inference_prosody
    cfg = ProsodyConfig.from_dict({"d_bins": 50, "b_edges": [0.0, 0.05, 0.18, 0.40]})
    tok = iu.Tok("en")
    txt = "I looked at a giant tree"
    _, words, groups = iu.partition(txt, "en", tok, vocab)
    print("[S3] words", words, "groups", [(g["w"], g["t0"], g["t1"]) for g in groups])
    vals = [{"D": 0.2, "B": 0.0, "P_hz": 200, "L_db": -20} for _ in words]
    vals[words.index("at")] = {"D": 0.10, "B": 0.02, "P_hz": 180, "L_db": -24}
    vals[words.index("a")] = {"D": 0.06, "B": 0.30, "P_hz": 220, "L_db": -26}
    gen = iu.gen_units(txt, "en", tok, vocab, vals)
    k = next(j for j, g in enumerate(gen["groups"]) if len(g["w"]) > 1)
    print("[S3] fused unit", [words[i] for i in gen["groups"][k]["w"]], gen["units"][k], gen["given"][k], gen["warnings"])
    assert abs(gen["units"][k]["D"] - 0.18) < 1e-9 and gen["units"][k]["B"] == 0.30
    ref = iu.gen_units("this is the prompt", "en", tok, vocab, [{"D": 0.2, "B": 0.05, "P": 40, "L": 30}] * 4)
    text, unit, given, nt = iu.build_sequence(gen, ref, vocab)
    pro = build_inference_prosody([unit], nt, cfg, "cpu", given=[given])
    t0, t1 = unit["u_t0"][k], unit["u_t1"][k]
    print("[S3] text", text, "nt", nt, "fused tokens", (t0, t1), "D ids", pro["D"][0, t0:t1].tolist(),
          "B ids", pro["B"][0, t0:t1].tolist(), "mB", pro["mB"][0, t0:t1].tolist())
    assert pro["D"][0, t0].item() == min(int(0.18 / (t1 - t0) / 0.01), 49)
    assert pro["mB"][0, :].sum().item() == len(unit["u_t0"]) - 1  # last prompt unit has no B
    print("[S3] gen seconds (lead 0.14)", round(iu.gen_seconds(gen, 0.14), 3))
    print("ALL DONE")


if __name__ == "__main__":
    main()
