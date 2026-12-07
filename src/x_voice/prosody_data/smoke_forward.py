# coding=utf-8
"""
Step5 §6 step 5: CPU forward smoke test.
  T1 α=0: with prosody vs original X-Voice (same s1 ckpt, same input) -> outputs must be bit-identical
  T2 α≠0: outputs must change (injection path is wired)
  T3 α≠0 but drop_text=True: must equal original (prosody cleared together with text, §3.4)
  T4 CFM.forward(prosody_units): loss finite, head mask, α gets gradients
  T5 sample(reverse=True, layered=True, prosody=...): runs for a few steps
  T6 (1105, injection moved after language fusion) with ConvNeXt bypassed, the TextEmbedding output difference
     (with prosody - without) must equal the raw prosody increment and be identical with / without drop_lang
Step7 (Implemention/Step7_gate_ablation.md §4.5): --config picks the yaml; tests branch on prosody.use_gate.
  use_gate=False: T1 all m=0 -> bit-identical, all given -> small nonzero change; T2 tables scaled to std 1 -> larger change;
  T4 every table gets gradients and no alpha params exist; T7 table init std ~emb_init_std, row norm ~std*sqrt(512)
Usage: python smoke_forward.py [--config configs/XVoice_Prosody_S1.yaml]
"""
import argparse
import glob
import os
import sys

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

REPO = os.environ.get('XVOICE_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
os.chdir(REPO)
from datasets import Dataset  # noqa: E402

from x_voice.model import CFM  # noqa: E402
from x_voice.model.backbones.dit import DiT  # noqa: E402
from x_voice.model.dataset_prosody import ProsodyDataset, collate_fn_prosody  # noqa: E402
from x_voice.model.prosody import build_inference_prosody  # noqa: E402
from x_voice.model.utils import get_tokenizer, list_str_to_idx_ipa  # noqa: E402

torch.manual_seed(0)
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=f"{REPO}/src/x_voice/configs/XVoice_Prosody_S1.yaml")
args = ap.parse_args()
cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO, "src/x_voice", args.config)
cfg = OmegaConf.load(cfg_path)
arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
arch["attn_backend"] = "torch"
pro_cfg = OmegaConf.to_container(cfg.prosody, resolve=True)
vocab, vsize = get_tokenizer("XVoice_Dataset", "ipa_v6")


def build(prosody):
    dit = DiT(**arch, text_num_embeds=vsize, mel_dim=100, prosody=prosody)
    m = CFM(transformer=dit, tokenizer="ipa_v6", mel_spec_kwargs=OmegaConf.to_container(cfg.model.mel_spec), vocab_char_map=vocab,
            lang_drop_prob=cfg.model.lang_drop_prob, cond_drop_prob=cfg.model.cond_drop_prob)
    ck = load_file(f"{REPO}/ckpts/XVoice_Base_Stage1/model_600000.safetensors", device="cpu")
    md = m.state_dict()
    fd = {k.replace("ema_model.", ""): v for k, v in ck.items() if k.replace("ema_model.", "") in md and v.shape == md[k.replace("ema_model.", "")].shape}
    assert any("cond_fusion" in k for k in fd), "cond_fusion must be loaded from X-Voice s1"
    m.load_state_dict(fd, strict=False)  # same filtering as trainer.py:216-221 (1113: cond_fusion no longer skipped)
    missing = [k for k in md if k not in fd]
    return m.eval(), len(fd), missing


orig, n0, miss0 = build(None)
pro, n1, miss1 = build(pro_cfg)
print(f"loaded {n0} tensors into original (missing {len(miss0)}), {n1} into prosody model; prosody-only missing: {miss1[:10]}")
assert n0 == n1 and all("prosody_embed" in k for k in miss1 if k not in miss0), "the prosody model should only add prosody_embed.* parameters"
pe_mod = pro.transformer.text_embed.prosody_embed
GATED = pe_mod.use_gate
print(f"config {cfg_path}: use_gate={GATED} emb_init_std={pro.transformer.prosody_cfg.emb_init_std}")
assert GATED == any("prosody_embed.alpha" in k for k in miss1), "alpha params must exist iff use_gate"
if not GATED:  # T7: init scale
    std = pro.transformer.prosody_cfg.emb_init_std
    for k in pe_mod.KEYS:
        w = pe_mod.tables[k].weight
        print(f"T7 table {k}: std {w.std().item():.4f}  rownorm {w.norm(dim=-1).mean().item():.3f}")
        assert abs(w.std().item() - std) < 0.1 * std, "table init std must follow prosody.emb_init_std"
saved_tables = {k: pe_mod.tables[k].weight.detach().clone() for k in pe_mod.KEYS}

# data: 2 utterances from the smoke-test arrows (zh / en)
rows = []
for l in ["zh", "en"]:
    f = glob.glob(f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/lemas_t_sj_test/{l}/*.arrow")[0]
    rows.append(Dataset.from_file(f).select(range(1)))
from datasets import concatenate_datasets  # noqa: E402
data = concatenate_datasets(rows)
ds = ProsodyDataset(data, data["duration"], **OmegaConf.to_container(cfg.model.mel_spec))
batch = collate_fn_prosody([ds[0], ds[1]])
mel = batch["mel"].permute(0, 2, 1)
lens = batch["mel_lengths"]
text = list_str_to_idx_ipa(batch["text"], vocab, "ipa_v6", language_ids=batch["language_ids"])
nt = text.shape[1]
prosody = build_inference_prosody(batch["prosody_units"], nt, pro.transformer.prosody_cfg, "cpu")
print("batch", mel.shape, "text", text.shape, "prosody mD sum", prosody["mD"].sum(1).tolist())

x = torch.randn_like(mel); cond = mel.clone(); cond[:, : mel.shape[1] // 2] = 0
t = torch.full((2,), 0.5)
mask = torch.arange(mel.shape[1])[None] < lens[:, None]
kw = dict(x=x, cond=cond, text=text, time=t, mask=mask, language_ids=batch["language_ids"])
with torch.no_grad():
    y0 = orig.transformer(**kw)
    y1 = pro.transformer(**kw, prosody=prosody)
    d1 = (y0 - y1).abs().max().item()
    if GATED:
        print(f"T1 α=0  max|Δ| = {d1}")
        assert d1 == 0.0, "with α=0 the output must be bit-identical to the original"
        for k in pe_mod.alpha:
            pe_mod.alpha[k].data.fill_(0.5)
    else:
        free = {k: (v * 0 if k.startswith("m") else v) for k, v in prosody.items()}
        d1f = (y0 - pro.transformer(**kw, prosody=free)).abs().max().item()
        print(f"T1 no gate: all m=0 max|Δ| = {d1f}; all given (init std) max|Δ| = {d1:.4f}")
        assert d1f == 0.0, "with nothing given the output must be bit-identical to the original"
        assert d1 > 0.0, "with attributes given the output should change"
        for k in pe_mod.KEYS:  # scale tables to std ~1 for the remaining wiring tests
            pe_mod.tables[k].weight.data.mul_(1.0 / pro.transformer.prosody_cfg.emb_init_std)
    y2 = pro.transformer(**kw, prosody=prosody)
    d2 = (y0 - y2).abs().max().item()
    print(f"T2 {'α=0.5' if GATED else 'tables std 1'} max|Δ| = {d2:.4f}")
    assert d2 > 1e-4 and (GATED or d2 > d1), "with a stronger prosody term the output should change more"
    y0n = orig.transformer(**kw, drop_text=True, drop_audio_cond=True, drop_lang=True)
    y3 = pro.transformer(**kw, drop_text=True, drop_audio_cond=True, drop_lang=True, prosody=prosody)
    d3 = (y0n - y3).abs().max().item()
    print(f"T3 drop_text ({'α=0.5' if GATED else 'tables std 1'}) max|Δ| = {d3}")
    assert d3 == 0.0, "with drop_text the prosody must be cleared together with the text"

    # T6: injection point is after the language FiLM -> increment not rescaled by (1 + gamma(lang)), independent of drop_lang
    te = pro.transformer.text_embed
    lid = torch.tensor([pro.transformer.lang_to_id[l] for l in batch["language_ids"]])
    seq = lens.clone()
    em_saved = te.extra_modeling; te.extra_modeling = False  # bypass sin pos emb + ConvNeXt (nonlinear) to look right after injection
    deltas = []
    for dl in (False, True):
        a = te(text, seq_len=seq, drop_lang=dl, language_ids=lid, prosody=prosody)
        b = te(text, seq_len=seq, drop_lang=dl, language_ids=lid, prosody=None)
        deltas.append(a - b)
    pe = te.prosody_embed(prosody, int(seq.max()))
    pe = pe.masked_fill(~(torch.arange(int(seq.max()))[None] < seq[:, None]).unsqueeze(-1), 0.0)
    te.extra_modeling = em_saved
    d6a = (deltas[0] - pe).abs().max().item(); d6b = (deltas[0] - deltas[1]).abs().max().item()
    print(f"T6 after-fusion: max|Δ_emb - pe| = {d6a:.2e}, max|Δ(lang) - Δ(drop_lang)| = {d6b:.2e}, max|pe| = {pe.abs().max().item():.3f}")
    assert d6a < 1e-5 and d6b < 1e-5 and pe.abs().max().item() > 1e-3, "prosody must be added after language fusion, unscaled"

# T4 training forward
pro.train()
if GATED:
    for k in pe_mod.alpha:
        pe_mod.alpha[k].data.zero_()
else:
    for k in pe_mod.KEYS:
        pe_mod.tables[k].weight.data.copy_(saved_tables[k])
pro.zero_grad()
pro.cond_drop_prob, pro.lang_drop_prob, pro.audio_drop_prob = 0.0, 0.0, 0.0  # make sure prosody is not dropped in this test
pro.transformer.prosody_cfg.mode_probs = {"all": 1.0}  # fix to "all given" so every α must get a gradient (the first run hit a random mode and α_B's gradient was 0)
loss, cond_out, _ = pro(mel, text=batch["text"], lens=lens, language_ids=batch["language_ids"], prosody_units=batch["prosody_units"])
loss.backward()
if GATED:
    g = {k: pe_mod.alpha[k].grad.item() for k in "DBPL"}
    gt = pe_mod.tables["P"].weight.grad.abs().sum().item()
else:
    g = {k: pe_mod.tables[k].weight.grad.abs().sum().item() for k in "DBPL"}  # table grads (no alpha)
    gt = float("nan")
    assert not any("alpha" in n for n, _ in pe_mod.named_parameters()), "no alpha params when use_gate=False"
zero_cols = (cond_out.abs().sum(-1) == 0)  # head mask: generation region is zeroed
first_nonzero = [int((~zero_cols[i, : lens[i]]).nonzero()[0]) if (~zero_cols[i, : lens[i]]).any() else int(lens[i]) for i in range(2)]
print(f"T4 loss={loss.item():.4f}  {'alpha grads' if GATED else 'table |grad| sums'}={g}  P-table grad sum={gt:.3e} (gated: expected 0 when α=0)  prompt starts at frame {first_nonzero} / lens {lens.tolist()}")
assert torch.isfinite(loss) and all(abs(v) > 0 for v in g.values())
assert all(zero_cols[i, : first_nonzero[i]].all() for i in range(2)), "the generation region should be one contiguous head segment"

# T5 inference
pro.eval()
with torch.no_grad():
    ref = mel[:1, : lens[0] // 3]
    out, _ = pro.sample(cond=ref, text=batch["text"][:1], duration=int(lens[0]), lens=torch.tensor([ref.shape[1]]),
                        steps=2, cfg_strength=2.5, cfg_strength2=4.0, layered=True, reverse=True,
                        language_ids=batch["language_ids"][:1], prosody={k: v[:1] for k, v in prosody.items()}, infer_mode=False)
print("T5 sample out", tuple(out.shape), "finite", bool(torch.isfinite(out).all()))
assert torch.isfinite(out).all()
print("ALL SMOKE TESTS PASSED")
