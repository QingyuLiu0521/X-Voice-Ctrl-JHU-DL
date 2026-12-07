# coding=utf-8
"""
Step5 word-level prosody control (Implemention/Step5_train.md §3).

  - ProsodyEmbedding (§3.1): 4 embedding tables, optionally with 4 scalar gates initialized to 0 (Step7, prosody.use_gate):
        use_gate=True  (Step5 S1 ckpts): ẽ_i = e_i + Σ_k α_k · m_i^k · E_k(x_i^k),  k ∈ {D, B, P, L}, E_k ~ N(0,1)
        use_gate=False (CtrlSpeech ditar.py:120-132): ẽ_i = e_i + Σ_k m_i^k · E_k(x_i^k), E_k ~ N(0, emb_init_std^2), no alpha params
  - prosody_stats: per-table row norm / adjacent-bin cosine (+ alpha) for training-time monitoring (Implemention/Step7_gate_ablation.md §4.3)
  - build_training_batch (§3.2-§3.3): from unit-level prosody, build per sample
        a head mask cut at a word boundary + token-level prosody ids and masks (structured sparse sampling)
  - build_inference_prosody (§5): token-level prosody at inference time (all / partial / none given)

Unit-level fields come from prosody_data/prepare_prosody_data.py:
  u_t0, u_t1 (token ranges), u_start, u_end (s), D, B (s), B_mask, P, P_mask, L, L_mask
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch
from torch import nn

MEL_FPS = 24000 / 256  # X-Voice mel frame rate, 93.75 fps


@dataclass
class ProsodyConfig:
    d_step: float = 0.01                 # Duration: token-level D_j/K_j quantized at 10 ms
    d_bins: int = 50                     # D table size (last bin = overflow); decided (1105) from the token-level D histogram
    b_edges: tuple = (0.0, 0.05, 0.18, 0.40)  # Boundary class edges (s), WordVoice get_dsp.py:95-123 (decided 1105): b0 <=0 / b1 <=50ms / b2 <=180ms / b3 <=400ms / b4 >400ms
    p_bins: int = 128                    # CtrlSpeech f0_to_coarse
    l_bins: int = 64                     # CtrlSpeech loudness_to_coarse
    mode_probs: dict = field(default_factory=lambda: {"all": 0.3, "none": 0.2, "sparse": 0.5})
    sparse_p_range: tuple = (0.0, 1.0)   # sparse mode: p ~ U(low, high)
    frac_lengths_mask: tuple = (0.4, 0.95)  # generation-region fraction range for the cut (decided 1105; X-Voice s1 uses (0.7, 1.0))
    single_unit: str = "full_mask"       # single-unit sentence: full_mask (no prompt) | drop (filtered in the dataset)
    use_gate: bool = True                # Step7: scalar gate alpha_k (init 0), as in Step5 S1; False = add embeddings directly (CtrlSpeech)
    emb_init_std: float | None = None    # Step7: None = nn.Embedding default N(0,1); required (e.g. 0.02) when use_gate is False

    @property
    def b_bins(self):
        return len(self.b_edges) + 1

    @classmethod
    def from_dict(cls, d: dict | None):
        if not d:
            return cls()
        d = dict(d)
        for k in ("b_edges", "sparse_p_range", "frac_lengths_mask"):
            if k in d:
                d[k] = tuple(d[k])
        if "mode_probs" in d:
            d["mode_probs"] = dict(d["mode_probs"])
        return cls(**d)


class ProsodyEmbedding(nn.Module):
    KEYS = ("D", "B", "P", "L")

    def __init__(self, text_dim: int, cfg: ProsodyConfig):
        super().__init__()
        sizes = {"D": cfg.d_bins, "B": cfg.b_bins, "P": cfg.p_bins, "L": cfg.l_bins}
        self.use_gate = cfg.use_gate
        self.tables = nn.ModuleDict({k: nn.Embedding(sizes[k], text_dim) for k in self.KEYS})
        if cfg.emb_init_std is not None:
            # Step7: CtrlSpeech re-initializes every nn.Embedding with normal_(0, 0.02) (ditar.py:124-132). None leaves the
            # default N(0,1) and draws no extra random numbers, so use_gate=True builds exactly as in Step5.
            for t in self.tables.values():
                nn.init.normal_(t.weight, mean=0.0, std=cfg.emb_init_std)
        if self.use_gate:
            # gates initialized to 0: at the start of training ẽ_i = e_i exactly, so X-Voice's pretrained representation is untouched (aaa_rp)
            self.alpha = nn.ParameterDict({k: nn.Parameter(torch.zeros(1)) for k in self.KEYS})
        else:
            # Step7 G3: N(0,1) rows (norm ~22.6) are larger than X-Voice text-embedding rows (~15.8) and would swamp them.
            # Step7 G4: no alpha registered, so a gate/ckpt mismatch fails on load instead of silently.
            assert cfg.emb_init_std is not None, "prosody.use_gate=false needs a small prosody.emb_init_std (e.g. 0.02)"

    def forward(self, prosody: dict, seq_len: int) -> torch.Tensor:
        """prosody: {k: LongTensor[b, nt], 'm'+k: FloatTensor[b, nt]}; returns [b, seq_len, text_dim].
        Truncated / padded the same way as text in TextEmbedding.forward (dit.py:121-122)."""
        out = 0
        for k in self.KEYS:
            ids, m = prosody[k], prosody["m" + k]
            ids, m = ids[:, :seq_len], m[:, :seq_len]
            if ids.shape[1] < seq_len:
                pad = seq_len - ids.shape[1]
                ids = nn.functional.pad(ids, (0, pad), value=0)
                m = nn.functional.pad(m, (0, pad), value=0.0)
            e = m.unsqueeze(-1).to(self.tables[k].weight.dtype) * self.tables[k](ids)
            out = out + (self.alpha[k] * e if self.use_gate else e)
        return out


@torch.no_grad()
def prosody_stats(pe: ProsodyEmbedding) -> dict:
    """Step7 §4.3: per table, mean row norm and mean adjacent-bin cosine (random rows ~0; ordinal structure -> >0),
    plus alpha and alpha*rownorm when gated. Same metrics as output/step6_bench/analysis/emb_structure.py."""
    out = {}
    for k in pe.KEYS:
        w = pe.tables[k].weight.float()
        wn = nn.functional.normalize(w, dim=-1)
        rn = w.norm(dim=-1).mean().item()
        out[f"{k}_rownorm"] = rn
        out[f"{k}_adjcos"] = (wn[1:] * wn[:-1]).sum(-1).mean().item()
        if pe.use_gate:
            a = pe.alpha[k].float().item()
            out[f"{k}_alpha"] = a
            out[f"{k}_eff"] = a * rn
    return out


# ---------------- quantization ----------------
def quant_d(d_tok: float, cfg: ProsodyConfig) -> int:
    # +1e-6 (1113): absorbs float error at exact multiples of d_step, e.g. 0.29 / 0.01 = 28.999999999999996 would floor to
    # bin 28 instead of 29. 1e-6 bins = 1e-8 s, far below LEMAS's 1 ms timestamp resolution, so real in-between values
    # (e.g. 0.2899 s -> bin 28) are unaffected. Shared by training (units_to_tokens) and inference (build_inference_prosody).
    return min(int(d_tok / cfg.d_step + 1e-6), cfg.d_bins - 1)


def quant_b(b: float, cfg: ProsodyConfig) -> int:
    # Same rule as WordVoice get_acoustic_boundaries (get_dsp.py:107-120): round to 2 decimals, right-closed classes (<=).
    b = round(b, 2)
    for i, e in enumerate(cfg.b_edges):
        if b <= e:
            return i
    return len(cfg.b_edges)


# ---------------- cut selection (§3.2) ----------------
def choose_cut(u_start: list, n_frames: int, cfg: ProsodyConfig, rng: random.Random):
    """Head mask: generation region [0, cut), prompt [cut, n_frames). Returns (cut_frame, k) where k is the first prompt unit index.
    Candidate cut = start time of every unit except the first; r = start / dur (dur from the real mel length, so LEMAS timestamps past the end are fine).
      1) if some r is in frac_lengths_mask, pick one uniformly at random
      2) otherwise pick a word boundary uniformly at random among all candidates (decided 1105; was: the largest r).
         Candidates starting inside the audio (r < 1) are preferred; only if none exists are all candidates used
      3) single unit: full_mask -> cut = n_frames (no prompt)"""
    dur = n_frames / MEL_FPS
    n = len(u_start)
    if n <= 1:
        return n_frames, n
    lo, hi = cfg.frac_lengths_mask
    cands = [k for k in range(1, n) if lo < u_start[k] / dur < hi]
    if not cands:
        cands = [k for k in range(1, n) if u_start[k] / dur < 1.0] or list(range(1, n))
    k = rng.choice(cands)
    cut = int(math.floor(u_start[k] * MEL_FPS))
    cut = max(1, min(cut, n_frames - 1))
    return cut, k


# ---------------- token-level prosody ----------------
def units_to_tokens(u: dict, nt: int, given: dict, cfg: ProsodyConfig):
    """Unit level -> token level. given[k] is a 0/1 list per unit (combined with the attribute's own availability mask).
    D_i = quant(D_j/K_j) on every token of the unit; B only on the unit's last token; P/L broadcast to all tokens."""
    ids = {k: [0] * nt for k in ProsodyEmbedding.KEYS}
    ms = {k: [0.0] * nt for k in ProsodyEmbedding.KEYS}
    for j, (t0, t1) in enumerate(zip(u["u_t0"], u["u_t1"])):
        t0, t1 = max(0, t0), min(nt, t1)
        if t1 <= t0:
            continue
        K = t1 - t0
        dq = quant_d(u["D"][j] / K, cfg)
        for t in range(t0, t1):
            if given["D"][j]:
                ids["D"][t], ms["D"][t] = dq, 1.0
            if given["P"][j] and u["P_mask"][j]:
                ids["P"][t], ms["P"][t] = u["P"][j], 1.0
            if given["L"][j] and u["L_mask"][j]:
                ids["L"][t], ms["L"][t] = u["L"][j], 1.0
        if given["B"][j] and u["B_mask"][j]:
            ids["B"][t1 - 1], ms["B"][t1 - 1] = quant_b(u["B"][j], cfg), 1.0
    return ids, ms


def sample_given(n_units: int, k_prompt: int, cfg: ProsodyConfig, rng: random.Random):
    """Structured sparse mask (§3.3; notes/aaa_rp.md:218-226):
      all: everything given; none: nothing given (prompt included; matches inference Free mode);
      sparse: prompt units [k_prompt, n) fully given, each (unit, attribute) pair in the generation region [0, k_prompt) given independently with prob p."""
    modes, probs = zip(*cfg.mode_probs.items())
    mode = rng.choices(modes, weights=probs)[0]
    if mode == "all":
        return {k: [1] * n_units for k in ProsodyEmbedding.KEYS}, mode
    if mode == "none":
        return {k: [0] * n_units for k in ProsodyEmbedding.KEYS}, mode
    p = rng.uniform(*cfg.sparse_p_range)
    g = {}
    for k in ProsodyEmbedding.KEYS:
        g[k] = [1 if j >= k_prompt else int(rng.random() < p) for j in range(n_units)]
    return g, mode


def build_training_batch(units: list[dict], lens: torch.Tensor, nt: int, cfg: ProsodyConfig, device, rng: random.Random | None = None, seq_len: int | None = None):
    """Per sample: head mask cut at a word boundary + token-level prosody.
    Returns rand_span_mask [b, n] (True = to predict, same semantics as X-Voice), prosody dict, info."""
    rng = rng or random
    b = len(units)
    n = int(seq_len) if seq_len is not None else int(lens.max().item())
    span = torch.zeros(b, n, dtype=torch.bool, device=device)
    pro = {k: torch.zeros(b, nt, dtype=torch.long) for k in ProsodyEmbedding.KEYS}
    pro.update({"m" + k: torch.zeros(b, nt) for k in ProsodyEmbedding.KEYS})
    modes = []
    for i, u in enumerate(units):
        nf = int(lens[i].item())
        cut, kp = choose_cut(u["u_start"], nf, cfg, rng)
        span[i, :cut] = True
        given, mode = sample_given(len(u["u_t0"]), kp, cfg, rng)
        modes.append(mode)
        ids, ms = units_to_tokens(u, nt, given, cfg)
        for k in ProsodyEmbedding.KEYS:
            pro[k][i] = torch.tensor(ids[k]); pro["m" + k][i] = torch.tensor(ms[k])
    pro = {k: v.to(device) for k, v in pro.items()}
    return span, pro, {"modes": modes}


def build_inference_prosody(units: list[dict], nt: int, cfg: ProsodyConfig, device, given: list[dict] | None = None):
    """Inference: given defaults to all given (Control mode); pass all zeros for Free mode, or per-unit 0/1 for Sparse mode."""
    b = len(units)
    pro = {k: torch.zeros(b, nt, dtype=torch.long) for k in ProsodyEmbedding.KEYS}
    pro.update({"m" + k: torch.zeros(b, nt) for k in ProsodyEmbedding.KEYS})
    for i, u in enumerate(units):
        g = given[i] if given is not None else {k: [1] * len(u["u_t0"]) for k in ProsodyEmbedding.KEYS}
        ids, ms = units_to_tokens(u, nt, g, cfg)
        for k in ProsodyEmbedding.KEYS:
            pro[k][i] = torch.tensor(ids[k]); pro["m" + k][i] = torch.tensor(ms[k])
    return {k: v.to(device) for k, v in pro.items()}
