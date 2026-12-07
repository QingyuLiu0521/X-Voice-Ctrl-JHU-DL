# coding=utf-8
"""
Step5 §5: inference-time unit partition. Turns (text, per-word prosody values) into the unit dicts consumed by
x_voice.model.prosody.build_inference_prosody, which expands units to tokens exactly as in training
(prosody.units_to_tokens: D_j / K_j on every token, B on the last token, P/L broadcast to all tokens).

Why a helper is needed: the expansion needs each word's token range [t0, t1) (K = t1 - t0). It comes from the same
text-only partition used in training (no LEMAS involved):
  zh             -> align_units.units_zh        (one unit per pinyin syllable = one Chinese character)
  en/de/es/fr    -> align_units.units_espeak    (DP between per-word IPA and the sentence IPA)
Words that espeak fuses inside the sentence (liaison, e.g. en-us "at a" -> 'æ|ɾ|ə') share one token range; in
training they formed ONE unit with ONE set of values, so their user values are combined here (Step5_train.md §5):
  D = sum of member D + member B between them (= first start to last end)   [needs D of every member]
  B = B of the last member
  P = geometric mean of member Hz (P_hz) if given in Hz, else rounded mean of member bins (P)
  L = mean of member dB (L_db) if given in dB, else rounded mean of member bins (L)
Remaining train/infer difference (known): in training, units were also merged when they shared a LEMAS word
(e.g. number + symbol); LEMAS words do not exist at inference, so only shared-token merges are reproduced.

Word values (one dict per word, None or missing keys = not given -> mask 0):
  D: seconds   B: seconds (pause after the word)   P: bin 0..127 or P_hz: Hz   L: bin 0..63 or L_db: dB
Prompt values: in training ("all"/"sparse" modes) prompt units always carry their prosody, so in control mode
the prompt should be given too. prompt_units_from_audio computes them like prepare_prosody_data.py, from the
prompt wav plus per-word (start, end) times that the caller supplies (e.g. MMS-FA, as LEMAS used).

Typical use:
  tok = Tok("en"); vocab = load_vocab(VOCAB)
  gen = gen_units("I looked at a giant tree", "en", tok, vocab, values)            # values: list per word
  ref = prompt_units_from_audio(ref_txt, "en", tok, vocab, wav, sr, word_times)
  text_ipa, unit, given, nt = build_sequence(gen, ref, vocab)
  prosody = build_inference_prosody([unit], nt, cfg, device, given=[given])
  model.sample(..., text=[text_ipa], prosody=prosody, reverse=True, duration=total_frames)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train", "datasets"))
sys.path.insert(0, HERE)
from ipa_v6_tokenizer import PhonemizeTextTokenizer, get_ipa_id  # noqa: E402

import align_units as au  # noqa: E402

EXTRACT_DIR = os.environ.get('XVOICE_EXTRACT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extract'))
VOCAB = os.path.join(HERE, "..", "..", "..", "data", "XVoice_Dataset_ipa_v6", "vocab.txt")
KEYS = ("D", "B", "P", "L")


def load_vocab(path=VOCAB):
    with open(path, encoding="utf-8") as f:
        return {line[:-1]: i for i, line in enumerate(f)}


def Tok(lang):
    return PhonemizeTextTokenizer(language=get_ipa_id(lang), with_stress=True)


def _extract_utils():
    if EXTRACT_DIR not in sys.path:
        sys.path.insert(0, EXTRACT_DIR)
    import utils as pl  # CtrlSpeech verbatim copy (f0_to_coarse, loudness_to_coarse); not modified
    return pl


# ---------------- partition ----------------
def partition(txt, lang, tok, vocab):
    """-> (ipa, words, groups). words: original-text words (zh: one per syllable/character; punctuation excluded).
    groups: [{"w": [word indices], "t0", "t1"}] in order; a group with several words = fused in the sentence IPA."""
    txt = txt.strip()
    ipa = tok([txt])
    if lang == "zh":
        units = au.units_zh(ipa, vocab)
    else:
        units = au.units_espeak(txt, ipa, tok, vocab, lang2=lang)   # raises ValueError if the text cannot be partitioned
    groups = []
    for i, u in enumerate(units):
        if groups and u["t0"] < groups[-1]["t1"]:          # shares tokens with the previous unit (same rule as merge_units)
            g = groups[-1]
            g["w"].append(i); g["t0"] = min(g["t0"], u["t0"]); g["t1"] = max(g["t1"], u["t1"])
        else:
            groups.append({"w": [i], "t0": u["t0"], "t1": u["t1"]})
    return ipa, [u["text"] for u in units], groups


# ---------------- combine word values into unit values ----------------
def _combine(vals, pl, warn):
    """vals: list of per-word dicts of one group -> unit dict of raw values + given flags."""
    vals = [v or {} for v in vals]
    out = {"D": 0.0, "B": 0.0, "P": 0, "L": 0}
    giv = {k: 0 for k in KEYS}
    # D: first start -> last end = sum(D) + inner pauses
    if all(v.get("D") is not None for v in vals):
        inner = [v.get("B") for v in vals[:-1]]
        if any(b is None for b in inner):
            warn.append("fused words: missing inner B treated as 0 when combining D")
        out["D"] = float(sum(v["D"] for v in vals) + sum(b or 0.0 for b in inner)); giv["D"] = 1
    elif any(v.get("D") is not None for v in vals):
        warn.append("fused words: D given for only some members -> D not given for this unit")
    if vals[-1].get("B") is not None:
        out["B"] = float(vals[-1]["B"]); giv["B"] = 1
    # P
    hz = [v["P_hz"] for v in vals if v.get("P_hz") is not None]
    bins = [v["P"] for v in vals if v.get("P") is not None and v.get("P_hz") is None]
    if hz and not bins:
        out["P"] = int(pl.f0_to_coarse(np.array([math.exp(np.mean(np.log(hz)))], np.float64))[0]); giv["P"] = 1
    elif hz or bins:
        allb = bins + [int(x) for x in pl.f0_to_coarse(np.array(hz, np.float64))] if hz else bins
        out["P"] = int(round(float(np.mean(allb)))); giv["P"] = 1
    # L
    db = [v["L_db"] for v in vals if v.get("L_db") is not None]
    lb = [v["L"] for v in vals if v.get("L") is not None and v.get("L_db") is None]
    if db and not lb:
        out["L"] = int(pl.loudness_to_coarse(np.array([float(np.mean(db))]))[0]); giv["L"] = 1
    elif db or lb:
        allb = lb + [int(x) for x in pl.loudness_to_coarse(np.array(db, np.float64))] if db else lb
        out["L"] = int(round(float(np.mean(allb)))); giv["L"] = 1
    return out, giv


def gen_units(txt, lang, tok, vocab, values=None):
    """Generation part. values: list (one entry per word of partition(...)[1]) of dicts or None; None -> nothing given (Free).
    Returns a part dict {ipa, words, groups, units:[{t0,t1,D,B,P,L}], given:[{D,B,P,L}], warnings}."""
    pl = _extract_utils()
    ipa, words, groups = partition(txt, lang, tok, vocab)
    if values is not None and len(values) != len(words):
        raise ValueError(f"got {len(values)} word values for {len(words)} words: {words}")
    units, given, warn = [], [], []
    for g in groups:
        vals = [values[i] if values is not None else None for i in g["w"]]
        u, gv = _combine(vals, pl, warn)
        u.update(t0=g["t0"], t1=g["t1"]); units.append(u); given.append(gv)
    return {"ipa": ipa, "words": words, "groups": groups, "units": units, "given": given, "warnings": warn}


def prompt_units_from_audio(txt, lang, tok, vocab, wav, sr, word_times):
    """Prompt part, attributes computed as in prepare_prosody_data.py on each unit's merged span.
    word_times: [(start, end)] seconds, one per word of partition(...)[1] (caller's aligner)."""
    import librosa
    if EXTRACT_DIR not in sys.path:
        sys.path.insert(0, EXTRACT_DIR)
    import pitch_interp as pi
    import extract_lemas_ctrlspeech as ex       # extract(): DIO+StoneMask f0 and A-weighted dB at 16 kHz / 100 fps
    from prepare_prosody_data import word_loudness_v2
    pl = _extract_utils()
    ipa, words, groups = partition(txt, lang, tok, vocab)
    if len(word_times) != len(words):
        raise ValueError(f"got {len(word_times)} word times for {len(words)} words: {words}")
    wav = np.asarray(wav, np.float32)
    if sr != ex.SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=ex.SR)
    f0_hz, _, loud_db, _ = ex.extract(wav)
    # training read these from Step4 .npy files stored as float16 (extract_lemas_ctrlspeech.py header); round the same way
    f0_hz, loud_db = np.asarray(f0_hz, np.float16), np.asarray(loud_db, np.float16)
    s = [float(word_times[g["w"][0]][0]) for g in groups]
    e = [float(word_times[g["w"][-1]][1]) for g in groups]
    D = [max(0.0, b - a) for a, b in zip(s, e)]
    B = [max(0.0, s[k + 1] - e[k]) for k in range(len(groups) - 1)] + [0.0]
    ids, _ = pi.word_pitch_ids(np.asarray(f0_hz, np.float64), [{"start": a, "end": b} for a, b in zip(s, e)])
    L, L_mask, _ = word_loudness_v2(np.asarray(loud_db, np.float64), [(int(a * 100), int(b * 100)) for a, b in zip(s, e)],
                                    pl.loudness_to_coarse)
    units, given = [], []
    for k, g in enumerate(groups):
        units.append({"t0": g["t0"], "t1": g["t1"], "D": D[k], "B": B[k],
                      "P": int(ids[k]) if ids is not None else 0, "L": int(L[k])})
        given.append({"D": 1, "B": 1, "P": int(ids is not None), "L": int(L_mask[k])})
    # B of the prompt's last unit is the sentence end -> never given (B_mask = 0, as in training)
    given[-1]["B"] = 0
    return {"ipa": ipa, "words": words, "groups": groups, "units": units, "given": given, "warnings": []}


# ---------------- assemble generation + prompt ----------------
def build_sequence(gen, prompt, vocab):
    """Text order = gen + " " + prompt (as inferencer_gp.py:179-187 with reverse=True). Prompt token ranges are shifted
    by len(gen tokens) + 1. Returns (text_ipa, unit, given, nt) for build_inference_prosody([unit], nt, cfg, dev, [given])."""
    parts = [p for p in (gen, prompt) if p is not None]
    text = " ".join(p["ipa"] for p in parts)
    full = au.full_tokens(text, vocab)
    unit = {k: [] for k in ("u_t0", "u_t1", "D", "B", "B_mask", "P", "P_mask", "L", "L_mask")}
    given = {k: [] for k in KEYS}
    off, rebuilt = 0, []
    for pi_, p in enumerate(parts):
        tk = au.full_tokens(p["ipa"], vocab)
        rebuilt += tk + ([" "] if pi_ < len(parts) - 1 else [])
        for u, g in zip(p["units"], p["given"]):
            unit["u_t0"].append(u["t0"] + off); unit["u_t1"].append(u["t1"] + off)
            for k in KEYS:
                unit[k].append(u[k])
            unit["B_mask"].append(1); unit["P_mask"].append(1); unit["L_mask"].append(1)  # availability is carried by `given`
            for k in KEYS:
                given[k].append(int(g[k]))
        off += len(tk) + 1
    assert rebuilt == full, "token offsets of the concatenated text do not match"
    if given["B"]:
        given["B"][-1] = 0  # the very last unit of the sequence has no following word (B_mask = 0 in training)
    return text, unit, given, len(full)


def gen_seconds(gen, lead_silence):
    """Control mode: generation-region length = leading silence + sum(D + B) (Step5_train.md §5). Needs all D and B."""
    if not all(g["D"] and g["B"] for g in gen["given"]):
        raise ValueError("gen_seconds needs D and B for every unit; otherwise estimate the length as X-Voice does")
    return lead_silence + sum(u["D"] + u["B"] for u in gen["units"])
