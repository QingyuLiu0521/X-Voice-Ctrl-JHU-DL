# coding=utf-8
"""
Step5 §2.3: original-text unit <-> LEMAS word <-> X-Voice IPA token alignment.

Principles:
  - The text fed to the model is the IPA produced by X-Voice's original
    pipeline (PhonemizeTextTokenizer v6 + str_to_list_ipa_v6) on the full
    original `txt`. It is byte-identical and never modified. Word boundaries
    are obtained on a side path only.
  - A "unit" is the object prosody is attached to. Each unit records:
    the LEMAS word range [j0, j1) and the token range [t0, t1).
  - Any sentence that cannot be aligned is dropped whole, and the drop
    reason is returned.

Language paths:
  zh: units are taken straight from the full-sentence IPA.
      A pure-Chinese jieba word -> each "|"-separated pinyin syllable is one unit (one character).
      A non-Chinese segment (English word / digit string) -> the whole IPA word is one unit.
      Pure-punctuation words do not become units.
  en/de/es/fr: units come from the original text cut with the
      Cross-Lingual F5-TTS tokenization regex
      (RelatedWork/code/Cross-Lingual_F5-TTS/src/f5_tts/model/utils.py:817-908).
      Each unit is phonemized on its own to count how many IPA words it
      yields (k_u); sum(k_u) must equal the number of non-punctuation words
      in the full-sentence IPA.
"""
import re

import regex

from x_voice.model.utils import str_to_list_ipa_v6

# ---- Tokenization regex from Cross-Lingual F5-TTS (utils.py:825-858), copied verbatim ----
_WCU = ("a-zA-Z" "À-˿Ḁ-ỿ" "Ͱ-Ͽἀ-῿" "Ѐ-ӿ" "֐-׿" "؀-ۿ")
_OTHER = "∑√∞≠≤→₱₹₽℃"
CL_TOKEN = re.compile(
    rf"[{_WCU}]+'[{_WCU}]+"
    r"|\d+\.\d+"
    r"|\d+-\d+"
    r"|[a-zA-Z]+-\d+"
    r"|\d+-[a-zA-Z]+"
    rf"|[{_WCU}0-9\$€£¢¥%{_OTHER}]+"
    r"|[㄀-鿿]"
    r"|[฀-๿]"
    r"|[぀-ゟ゠-ヿ]"
    r"|[가-힣ᄀ-ᇿ㄰-㆏]"
    r"|\s+"
    r"|\S"
)
CL_COUNTABLE = re.compile(
    rf"^[{_WCU}]+(?:'[{_WCU}]+)?$"
    r"|^[㄀-鿿]$" r"|^[฀-๿]$" r"|^[぀-ゟ゠-ヿ]$" r"|^[가-힣ᄀ-ᇿ㄰-㆏]$"
)


def norm(s):
    """Normalization for matching: lowercase, keep letters and digits only (Unicode-aware)."""
    return regex.sub(r"[^\p{L}\p{N}]", "", s.lower())


def is_punct_word(w):
    return norm(w) == ""


# ---------------- IPA side: token range of each IPA word / syllable ----------------
def tokens_of(ipa_piece, vocab):
    """Token list for one IPA piece (one word, or one syllable inside a zh word).
    Reproduces str_to_list_ipa_v6 plus list_str_to_idx_ipa's fallback for unknown tokens (model/utils.py:211-222)."""
    out = []
    for tok in str_to_list_ipa_v6(ipa_piece):
        if tok in vocab or tok == "…":
            out.append(tok)
        else:
            out.extend(list(tok))  # utils.py:217-220: unknown token is split into characters
    return out


def full_tokens(ipa, vocab):
    out = []
    for tok in str_to_list_ipa_v6(ipa):
        if tok in vocab or tok == "…":
            out.append(tok)
        else:
            out.extend(list(tok))
    return out


def ipa_word_spans(ipa, vocab):
    """Split the full-sentence IPA by spaces. Returns [(word_str, t0, t1)] such that the per-word
    tokens, joined with " " tokens, are exactly full_tokens(ipa) (asserted)."""
    ref = full_tokens(ipa, vocab)
    words = [w for w in ipa.split(" ")]
    spans, t, rebuilt = [], 0, []
    nonempty = [w for w in words if w]
    for i, w in enumerate(nonempty):
        tk = tokens_of(w, vocab)
        spans.append((w, t, t + len(tk)))
        rebuilt += tk
        t += len(tk)
        if i < len(nonempty) - 1:
            rebuilt.append(" ")
            t += 1
    assert rebuilt == ref, "per-word token reconstruction != full-sentence tokens"
    return spans, ref


# ---------------- original text <-> LEMAS words ----------------
def align_text_units_to_lemas(units, lemas_words, max_join=3, max_gap=12):
    """units: [{'text', 'countable'}]; lemas_words: [str].
    Returns [(j0, j1)] for each unit, or raises ValueError(reason).
    Countable units are matched by string (allowing 1..max_join units <-> 1..max_join words joined);
    non-countable units (numbers/symbols) take all LEMAS words between the anchors on either side."""
    L = [norm(w) for w in lemas_words]
    res = [None] * len(units)
    i = j = 0
    while i < len(units):
        u = units[i]
        if u["countable"]:
            done = False
            for nu in range(1, max_join + 1):
                if i + nu > len(units) or not all(x["countable"] for x in units[i:i + nu]):
                    break
                su = "".join(norm(x["text"]) for x in units[i:i + nu])
                for nw in range(1, max_join + 1):
                    if j + nw > len(L):
                        break
                    if "".join(L[j:j + nw]) == su:
                        if nu == 1:
                            res[i] = (j, j + nw)
                        else:  # several original-text units join into one LEMAS word: they share that word's range
                            for k in range(nu):
                                res[i + k] = (j, j + nw)
                        i += nu; j += nw; done = True
                        break
                if done:
                    break
            if not done:
                raise ValueError(f"word_mismatch:{u['text']}|{lemas_words[j] if j < len(L) else 'EOS'}")
        else:
            # consecutive non-countable units: the LEMAS words between the anchors belong to the first one, the rest share that range
            k = i
            while k < len(units) and not units[k]["countable"]:
                k += 1
            if k == len(units):
                j_end = len(L)
            else:
                nxt = norm(units[k]["text"])
                cands = [jj for jj in range(j + 1, min(len(L), j + 1 + max_gap)) if L[jj] == nxt or nxt.startswith(L[jj])]
                if not cands:
                    raise ValueError(f"anchor_not_found:{units[i]['text']}")
                j_end = cands[0]
            if j_end <= j:
                raise ValueError(f"empty_span:{units[i]['text']}")
            for kk in range(i, k):
                res[kk] = (j, j_end)
            i, j = k, j_end
    if j != len(L):
        raise ValueError(f"lemas_left:{len(L) - j}")
    return res


# ---------------- per-language units ----------------
def _phones(ipa_words):
    """IPA words -> phone sequence (split on |, stress marks removed), used for similarity comparison."""
    out = []
    for w in ipa_words:
        out += [p.replace("ˈ", "").replace("ˌ", "") for p in w.split("|") if p]
    return [p for p in out if p]


def _ndist(a, b):
    """Normalized Levenshtein distance between phone sequences, in [0, 1]."""
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for x in a:
        cur = [prev[0] + 1]
        for k, y in enumerate(b):
            cur.append(min(prev[k + 1] + 1, cur[k] + 1, prev[k] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


MERGE_PENALTY = 0.5   # r units -> 1 word
SPLIT_PENALTY = 0.5   # 1 unit -> k words: penalty per extra word
# Both penalties make DP prefer 1:1 whenever the counts allow it. Without them, 'like a giant' would be wrongly aligned as
# like->'lˈaɪk ɐ', a+giant->'dʒˈaɪənt', because standalone 'a' is 'ˈeɪ' while in context it is 'ɐ'.
MAX_MOVE_COST = 0.67   # a single step this dissimilar is treated as misaligned (merges / multi-word expansions)
CONTENT_MOVE_COST = 0.5  # cap for a content word (>= 3 phones) in a 1:1 step; see the comment inside units_espeak
ALIGN_VERSION = 3  # v2: content-word cap 0.5; v3: single-letter function word readings + curly apostrophe normalization
MAX_MEAN_COST = 0.35


# espeak reads an isolated single letter as its letter name (measured fr: y -> i|ɡ|ʁ|ˈɛ|k, C -> s|ˈe, d -> d|ˈe),
# so standalone phonemization of single-letter function words uses a fixed reading instead (align v3, 1104)
SINGLE_LETTER_PHONES = {
    "fr": {"y": ["i"], "a": ["a"], "à": ["a"]},
    "es": {"y": ["i"], "a": ["a"], "o": ["o"], "e": ["e"], "u": ["u"]},
    "en": {"a": ["ə"]},
}
# same as X-Voice ipa_v6_tokenizer SYMBOLS_MAPPING: curly quotes -> straight quote, otherwise C’est is split by the CL regex into C + est
APOS_MAP = str.maketrans({"’": "'", "‘": "'"})


def _unit_phones(text, tokenizer, lang2):
    fixed = SINGLE_LETTER_PHONES.get(lang2, {}).get(text.lower())
    if fixed is not None:
        return list(fixed)
    return _phones([w for w in tokenizer([text]).split(" ") if w and not is_punct_word(w)])


def units_espeak(txt, ipa, tokenizer, vocab, lang2=None):
    """en/de/es/fr. Original-text units <-> full-sentence IPA words, aligned by DP over phone similarity.
    Allowed moves: 1 unit -> k IPA words (numbers etc. expand), or r=2..3 units -> 1 IPA word
    (espeak liaison inside the sentence, e.g. en-us 'at a' -> 'æ|ɾ|ə', 'from the' -> 'f|ɹ|ʌ|m|ð|ə').
    Merged units share one token range (u['group'] equal). Returns units: [{'text','countable','t0','t1','group'}]."""
    toks = [t for t in CL_TOKEN.findall(txt.translate(APOS_MAP)) if t.strip() and norm(t)]
    units = [{"text": t, "countable": bool(CL_COUNTABLE.fullmatch(t))} for t in toks]
    spans, _ = ipa_word_spans(ipa, vocab)
    content = [(w, t0, t1) for (w, t0, t1) in spans if not is_punct_word(w)]
    if not units or not content:
        raise ValueError("empty")
    P = [_unit_phones(u["text"], tokenizer, lang2) for u in units]
    W = [_phones([w]) for (w, _, _) in content]
    n, m = len(units), len(content)
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    bp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for a in range(n + 1):
        for b in range(m + 1):
            if dp[a][b] == INF or (a == n and b == m):
                continue
            if a < n:  # 1 unit -> k words
                for k in range(1, 9):  # numbers can expand into many words, e.g. 180 -> one hundred and eighty
                    if b + k > m:
                        break
                    c = _ndist(P[a], [p for x in W[b:b + k] for p in x])
                    # function words with <= 2 phones change a lot when weakened in the sentence (en 'a': ˈeɪ -> ɐ), so do not apply the per-step cap to them; they still count toward the mean cost
                    # content words (>= 3 phones) are tightened to 0.5 in the 1:1 case (align v2, 1104): in v1, with cap 0.67,
                    # 'that it was a' was wrongly aligned as that->'ðɐɾɪt', it+was+a->'wʌzɐ' (total cost 1.60 vs 1.65 for the correct path)
                    cap = CONTENT_MOVE_COST if len(P[a]) > 2 else 1.0
                    cc = c + SPLIT_PENALTY * (k - 1)
                    if c <= cap and dp[a][b] + cc < dp[a + 1][b + k]:
                        dp[a + 1][b + k] = dp[a][b] + cc; bp[a + 1][b + k] = (a, b, c)
            for r in (2, 3):  # r units -> 1 word
                if a + r <= n and b < m:
                    c = _ndist([p for x in P[a:a + r] for p in x], W[b])
                    if c <= MAX_MOVE_COST and dp[a][b] + c + MERGE_PENALTY < dp[a + r][b + 1]:
                        dp[a + r][b + 1] = dp[a][b] + c + MERGE_PENALTY; bp[a + r][b + 1] = (a, b, c)
    if dp[n][m] == INF:
        raise ValueError("ipa_dp_fail")
    moves, a, b = [], n, m
    while (a, b) != (0, 0):
        pa, pb, c = bp[a][b]
        moves.append((pa, a, pb, b, c)); a, b = pa, pb
    moves.reverse()
    mean_raw = sum(mv[4] for mv in moves) / len(moves)   # mean of the raw similarity cost only (penalties excluded)
    if mean_raw > MAX_MEAN_COST:
        raise ValueError(f"ipa_dp_mean_cost:{mean_raw:.2f}")
    for g, (ua, ub, wa, wb, c) in enumerate(moves):
        for k in range(ua, ub):
            units[k]["t0"], units[k]["t1"], units[k]["group"] = content[wa][1], content[wb - 1][2], g
    return units


def units_zh(ipa, vocab):
    """zh: units taken from the IPA. Returns [{'text','countable','kind','t0','t1'}]."""
    spans, _ = ipa_word_spans(ipa, vocab)
    units = []
    for w, t0, t1 in spans:
        if is_punct_word(w):
            continue
        parts = w.split("|")
        # pure-Chinese word: one pinyin syllable per part. Neutral tone has no digit in X-Voice output (e.g. ge, men, le).
        # In ASCII segments each part is a single character (ipa_v6_tokenizer.py Case A), so also require at least one part with a tone digit or length >= 2.
        if all(re.fullmatch(r"[a-zü]+[1-5]?", p) for p in parts) and any(re.search(r"[1-5]$", p) or len(p) >= 2 for p in parts):
            t = t0
            for p in parts:
                n = len(tokens_of(p, vocab))
                units.append({"text": p, "countable": True, "kind": "han", "t0": t, "t1": t + n})
                t += n
            assert t == t1, "zh syllable token split mismatch"
        else:
            txt = "".join(parts)
            units.append({"text": txt, "countable": bool(re.fullmatch(r"[A-Za-z]+", txt)), "kind": "other", "t0": t0, "t1": t1})
    return units


def align_zh_to_lemas(units, lemas_words):
    """zh: Chinese characters match 1:1 in order, comparing toneless pinyin; for a polyphone/sandhi tone difference only the letters are checked.
    English words match by string; digit strings and the like use the anchor rule."""
    def toneless(s):
        return re.sub(r"[0-9]", "", norm(s))
    L = lemas_words
    res, i, j = [None] * len(units), 0, 0
    syl_mismatch = 0
    while i < len(units):
        u = units[i]
        if u["kind"] == "han":
            if j >= len(L):
                raise ValueError("lemas_short")
            if toneless(u["text"]) != toneless(L[j]):
                syl_mismatch += 1
                if syl_mismatch > 2:  # tolerate a few polyphone differences; beyond that, treat as misaligned
                    raise ValueError(f"zh_syl_mismatch:{u['text']}|{L[j]}")
            res[i] = (j, j + 1); i += 1; j += 1
        elif u["countable"]:
            # compare with tones removed: a neutral-tone single-letter syllable from X-Voice (e.g. 啊 -> 'a') is not recognised as Chinese, but LEMAS gives 'a5'
            if j < len(L) and toneless(u["text"]) == toneless(L[j]):
                res[i] = (j, j + 1); i += 1; j += 1
            else:
                raise ValueError(f"zh_word_mismatch:{u['text']}|{L[j] if j < len(L) else 'EOS'}")
        else:
            k = i
            while k < len(units) and units[k]["kind"] == "other" and not units[k]["countable"]:
                k += 1
            if k == len(units):
                j_end = len(L)
            else:
                nxt = units[k]
                key = toneless(nxt["text"]) if nxt["kind"] == "han" else norm(nxt["text"])
                cands = [jj for jj in range(j + 1, min(len(L), j + 13))
                         if (toneless(L[jj]) if nxt["kind"] == "han" else norm(L[jj])) == key]
                if not cands:
                    raise ValueError(f"zh_anchor_not_found:{u['text']}")
                j_end = cands[0]
            if j_end <= j:  # e.g. a trailing digit string at the end of the sentence after LEMAS words are used up
                raise ValueError(f"empty_span:{u['text']}")
            for kk in range(i, k):
                res[kk] = (j, j_end)
            i, j = k, j_end
    if j != len(L):
        raise ValueError(f"lemas_left:{len(L) - j}")
    return res, syl_mismatch
