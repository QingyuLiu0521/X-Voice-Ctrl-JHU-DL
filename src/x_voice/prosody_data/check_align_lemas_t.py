# coding=utf-8
"""
Step5 §6 step 2: validate original-text <-> LEMAS <-> IPA alignment on LEMAS_t (5 languages x 100 utterances).

For each utterance:
  1. ipa = PhonemizeTextTokenizer_v6(lang)([txt.strip()])  (same call as X-Voice prepare_ipa.py:process_batch)
  2. Build units with align_units (zh: from the IPA; others: original text + per-unit phonemization counts)
  3. Align units to LEMAS words
  4. Cross-check: our token reconstruction == the length of X-Voice list_str_to_idx_ipa([ipa]) (byte-identity check)
Output: summary.json (success rate and failure reasons per language), examples.txt (sample successes and failures)
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train", "datasets"))  # same as prepare_ipa.py, which imports ipa_v6_tokenizer directly

from ipa_v6_tokenizer import PhonemizeTextTokenizer, get_ipa_id  # noqa: E402
from x_voice.model.utils import list_str_to_idx_ipa  # noqa: E402

import align_units as au  # noqa: E402

LANGS = ["zh", "en", "de", "es", "fr"]


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return {line[:-1]: i for i, line in enumerate(f)}  # same as get_tokenizer: char[:-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS_t/metadata")
    ap.add_argument("--vocab", default=os.path.join(HERE, "..", "..", "..", "data", "XVoice_Dataset_ipa_v6", "vocab.txt"))
    ap.add_argument("--out", default=f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/align_lemas_t")
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances per language (0 = all)")
    ap.add_argument("--dump-units", type=int, default=0, help="per language, write full unit/LEMAS/token mappings for the first N successful utterances")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vocab = load_vocab(a.vocab)
    summ, ex = {}, []
    for l in LANGS:
        tok = PhonemizeTextTokenizer(language=get_ipa_id(l), with_stress=True)  # prepare_ipa.py:36
        ok, reasons, n_units, n_syl_mis, tok_check_fail = 0, collections.Counter(), 0, 0, 0
        n_merged = 0
        n = 0
        for line in open(os.path.join(a.meta, l, f"{l}000.jsonl")):
            if a.limit and n >= a.limit:
                break
            d = json.loads(line); n += 1
            txt = d["txt"].strip()
            W = [w["word"] for w in d["align"]["words"]]
            try:
                ipa = tok([txt])
                ref_ids = list_str_to_idx_ipa([ipa], vocab, "ipa_v6", language_ids=[l])[0]
                full = au.full_tokens(ipa, vocab)
                if len(full) != len(ref_ids):
                    tok_check_fail += 1
                    raise ValueError(f"token_count_vs_xvoice:{len(full)}vs{len(ref_ids)}")
                if l == "zh":
                    units = au.units_zh(ipa, vocab)
                    rng, sm = au.align_zh_to_lemas(units, W)
                    n_syl_mis += sm
                else:
                    units = au.units_espeak(txt, ipa, tok, vocab, lang2=l)
                    rng = au.align_text_units_to_lemas(units, W)
                    gs = collections.Counter(u["group"] for u in units)
                    n_merged += sum(c for c in gs.values() if c > 1)
                    if any(c > 1 for c in gs.values()) and sum(1 for e in ex if e.startswith(f"[{l} MERGE")) < 3:
                        ex.append(f"[{l} MERGE] " + " ".join(u["text"] for u in units if gs[u["group"]] > 1) + f" || {ipa[:150]}")
                ok += 1; n_units += len(units)
                if ok <= a.dump_units:
                    full_t = au.full_tokens(ipa, vocab)
                    ex.append(f"[{l} DUMP] {txt}\n" + "\n".join(
                        f"    {u['text']:<14} LEMAS={W[r[0]:r[1]]}  tokens={''.join(full_t[u['t0']:u['t1']])}" for u, r in zip(units, rng)))
                if ok <= 2:
                    ex.append(f"[{l} OK] {txt[:100]}\n  IPA: {ipa[:160]}\n  " + " | ".join(
                        f"{u['text']}->{W[r[0]:r[1]]}@t[{u['t0']},{u['t1']})" for u, r in list(zip(units, rng))[:12]))
            except (ValueError, AssertionError) as e:
                key = str(e).split(":")[0]
                reasons[key] += 1
                if reasons[key] <= 3:
                    ex.append(f"[{l} FAIL {e}] {txt[:120]}\n  LEMAS: {W[:30]}")
        summ[l] = {"n": n, "ok": ok, "ok_rate": ok / n, "fail_reasons": dict(reasons),
                   "units_per_ok_utt": n_units / max(ok, 1), "zh_syllable_mismatch_total": n_syl_mis,
                   "token_count_check_fail": tok_check_fail,
                   "units_in_liaison_merges": n_merged}
        print(l, summ[l], flush=True)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(a.out, "examples.txt"), "w").write("\n".join(ex))


if __name__ == "__main__":
    main()
