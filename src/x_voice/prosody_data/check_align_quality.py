# coding=utf-8
"""
Step5: systematic check of en/de/es/fr DP alignment quality (does not modify align_units.py and does not affect the running step 4).

Idea: content words (>= 3 phones when phonemized on their own) sound almost the same standalone and inside the sentence.
For every unit aligned 1:1 to exactly one IPA word, compute the normalized edit distance
between its standalone phones and the phones of the tokens it was assigned to
(same _phones / _ndist as the DP: stress marks removed, 0 = identical, 1 = completely different).
Large distance -> probably misaligned (prosody attached to the wrong tokens).
Output: distance distribution per language, suspicious rate at several thresholds, and sample suspicious cases for manual review.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train", "datasets"))
from ipa_v6_tokenizer import PhonemizeTextTokenizer, get_ipa_id  # noqa: E402

import align_units as au  # noqa: E402
from prepare_prosody_data import CachedTok, load_vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS/metadata")
    ap.add_argument("--shards", default="en:en000,en:en013,de:de000,de:de007,es:es000,es:es011,fr:fr000,fr:fr004")
    ap.add_argument("--per-shard", type=int, default=1500)
    ap.add_argument("--out", default=f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/align_quality")
    ap.add_argument("--vocab", default=os.path.join(HERE, "..", "..", "..", "data", "XVoice_Dataset_ipa_v6", "vocab.txt"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vocab = load_vocab(a.vocab)
    dists = collections.defaultdict(list)
    cnt = collections.defaultdict(collections.Counter)
    sus = collections.defaultdict(list)
    mdists = collections.defaultdict(list); msize = collections.defaultdict(collections.Counter); msus = collections.defaultdict(list)
    toks = {}
    for item in a.shards.split(","):
        lang, shard = item.split(":")
        if lang not in toks:
            toks[lang] = PhonemizeTextTokenizer(language=get_ipa_id(lang), with_stress=True)
        tok = toks[lang]; ctok = CachedTok(tok)
        with open(os.path.join(a.meta, lang, f"{shard}.jsonl"), encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= a.per_shard:
                    break
                d = json.loads(line)
                txt = d["txt"].strip()
                try:
                    ipa = tok([txt])
                    units = au.units_espeak(txt, ipa, ctok, vocab, lang2=lang)
                    au.align_text_units_to_lemas(units, [w["word"] for w in d["align"]["words"]])
                except (ValueError, AssertionError):
                    cnt[lang]["utt_fail"] += 1
                    continue
                cnt[lang]["utt_ok"] += 1
                spans, _ = au.ipa_word_spans(ipa, vocab)
                span_of = {(t0, t1): w for (w, t0, t1) in spans}
                gsize = collections.Counter(u["group"] for u in units)
                seen_g = set()
                for u in units:
                    cnt[lang]["units"] += 1
                    if gsize[u["group"]] > 1:
                        cnt[lang]["merged"] += 1
                        g = u["group"]
                        if g in seen_g:
                            continue
                        seen_g.add(g)
                        mem = [x for x in units if x["group"] == g]
                        w = span_of.get((u["t0"], u["t1"]))
                        if w is None:
                            continue
                        Pm = [p for x in mem for p in au._unit_phones(x["text"], ctok, lang)]
                        dm = au._ndist(Pm, au._phones([w]))
                        mdists[lang].append(dm); msize[lang][len(mem)] += 1
                        if dm > 0.4 and len(msus[lang]) < 25:
                            msus[lang].append(f"{dm:.2f}  {' + '.join(x['text'] for x in mem)!r}: alone={'|'.join(Pm)}  in-sentence={w}   || {txt[:100]}")
                        continue
                    w = span_of.get((u["t0"], u["t1"]))
                    if w is None:  # spans several IPA words (number expansion etc.)
                        cnt[lang]["multiword"] += 1; continue
                    P = au._unit_phones(u["text"], ctok, lang)
                    if len(P) < 3:
                        cnt[lang]["short"] += 1; continue
                    dd = au._ndist(P, au._phones([w]))
                    dists[lang].append(dd)
                    if dd > 0.5 and len(sus[lang]) < 25:
                        sus[lang].append(f"{dd:.2f}  {u['text']!r}: alone={'|'.join(P)}  in-sentence={w}   || {txt[:110]}")
    summ = {}
    for lang in dists:
        x = np.array(dists[lang])
        summ[lang] = dict(cnt[lang])
        summ[lang].update({"checked_content_units": int(len(x)),
                           "dist_median": float(np.median(x)), "dist_p90": float(np.percentile(x, 90)),
                           "frac_eq0": float((x == 0).mean()),
                           "frac_gt0.34": float((x > 0.34).mean()), "frac_gt0.5": float((x > 0.5).mean()),
                           "frac_gt0.67": float((x > 0.67).mean())})
        m = np.array(mdists[lang]) if mdists[lang] else np.zeros(1)
        summ[lang].update({"merge_groups": int(len(mdists[lang])), "merge_group_sizes": dict(msize[lang]),
                           "merge_dist_median": float(np.median(m)), "merge_frac_gt0.4": float((m > 0.4).mean()),
                           "merge_frac_gt0.5": float((m > 0.5).mean())})
        print(lang, summ[lang], flush=True)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "suspicious.txt"), "w") as f:
        for lang in sus:
            f.write(f"===== {lang} 1:1 =====\n" + "\n".join(sus[lang]) + "\n")
        for lang in msus:
            f.write(f"===== {lang} merged groups =====\n" + "\n".join(msus[lang]) + "\n")


if __name__ == "__main__":
    main()
