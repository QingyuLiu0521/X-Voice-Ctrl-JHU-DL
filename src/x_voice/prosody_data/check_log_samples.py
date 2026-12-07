# coding=utf-8
"""
1114: CPU check of the new trainer.py log_samples path (prosody model: reverse=True, gen_free + gen_control).
Replicates trainer.py's sample block on 1 zh + 1 en utterance from the smoke-test arrows, with the ONLINE weights
of the current model_last.pt (same weights trainer.py uses for samples). Writes wavs to logs/check_log_samples/.
Usage: python check_log_samples.py [steps]   (default 32 = nfe_step used in training)
"""
import glob
import os
import sys

import torch
import torchaudio
from datasets import Dataset, concatenate_datasets
from omegaconf import OmegaConf

REPO = os.environ.get('XVOICE_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
os.chdir(REPO)
from x_voice.infer.utils_infer import cfg_strength, load_vocoder, nfe_step, sway_sampling_coef  # noqa: E402
from x_voice.model import CFM  # noqa: E402
from x_voice.model.backbones.dit import DiT  # noqa: E402
from x_voice.model.dataset_prosody import ProsodyDataset, collate_fn_prosody  # noqa: E402
from x_voice.model.trainer import build_sample_prosody  # noqa: E402
from x_voice.model.utils import get_tokenizer  # noqa: E402

steps = int(sys.argv[1]) if len(sys.argv) > 1 else nfe_step
out_dir = f"{REPO}/logs/check_log_samples"
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(0)

cfg = OmegaConf.load(f"{REPO}/src/x_voice/configs/XVoice_Prosody_S1.yaml")
arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
arch["attn_backend"] = "torch"
vocab, vsize = get_tokenizer("XVoice_Dataset", "ipa_v6")
dit = DiT(**arch, text_num_embeds=vsize, mel_dim=100, prosody=OmegaConf.to_container(cfg.prosody, resolve=True))
model = CFM(transformer=dit, tokenizer="ipa_v6", mel_spec_kwargs=OmegaConf.to_container(cfg.model.mel_spec), vocab_char_map=vocab,
            lang_drop_prob=cfg.model.lang_drop_prob, cond_drop_prob=cfg.model.cond_drop_prob)

ck_path = f"{REPO}/ckpts/XVoice_Prosody_S1_vocos_ipa_v6_XVoice_Dataset/model_last.pt"
ck = torch.load(ck_path, map_location="cpu", weights_only=True)
sd = {k.replace("module.", ""): v for k, v in ck["model_state_dict"].items()}
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"loaded online weights of {ck_path} at update {ck.get('update')}; missing {len(missing)} unexpected {len(unexpected)}")
assert not [k for k in missing if "mel_spec" not in k], missing[:10]
print("alpha", {k: round(v.item(), 4) for k, v in model.transformer.text_embed.prosody_embed.alpha.items()})
del ck, sd
model.eval()

vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=cfg.model.vocoder.local_path, device="cpu")
sr = model.mel_spec.target_sample_rate

for lang in ["zh", "en"]:
    f = sorted(glob.glob(f"{os.environ.get('XVOICE_OUTPUT_DIR', 'outputs')}/step5_stats/lemas_t_sj_test/{lang}/*.arrow"))[0]
    d = Dataset.from_file(f)
    i = min(range(min(50, len(d))), key=lambda j: abs(d[j]["duration"] - 6.0))  # an utterance close to 6 s (keeps CPU time small)
    data = concatenate_datasets([d.select([i])])
    ds = ProsodyDataset(data, data["duration"], **OmegaConf.to_container(cfg.model.mel_spec))
    batch = collate_fn_prosody([ds[0]])

    # ---- same as trainer.py log_samples block ----
    text_inputs = batch["text"]
    mel_spec = batch["mel"].permute(0, 2, 1)
    mel_lengths = batch["mel_lengths"]
    current_ids = batch["language_ids"]
    prosody_units = batch.get("prosody_units")
    ref_audio_len = mel_lengths[0]
    infer_text = [text_inputs[0] + (["_ _"] if isinstance(text_inputs[0], list) else "_ _") + text_inputs[0]]
    infer_ids = [current_ids[0]]
    is_prosody = prosody_units is not None and getattr(model.transformer, "prosody_cfg", None) is not None
    variants = {"gen": None}
    if is_prosody:
        variants = {"gen_free": None}
        pro_ctrl = build_sample_prosody(model, text_inputs[0], infer_text[0], current_ids[0], prosody_units[0], "cpu")
        if pro_ctrl is not None:
            variants["gen_control"] = pro_ctrl
    print(f"[{lang}] row {i} dur {d[i]['duration']:.2f}s ref_len {int(ref_audio_len)} variants {list(variants)}"
          + (f" control mD/mP/mL/mB sums {[int(pro_ctrl['m' + k].sum()) for k in 'DPLB']}" if 'gen_control' in variants else ""))
    with torch.inference_mode():
        gens = {}
        for tag, pro in variants.items():
            torch.manual_seed(0)  # same noise for free / control so the difference comes from prosody only
            generated, _ = model.sample(cond=mel_spec[0][:ref_audio_len].unsqueeze(0), text=infer_text, duration=ref_audio_len * 2,
                                        steps=steps, cfg_strength=cfg_strength, sway_sampling_coef=sway_sampling_coef,
                                        language_ids=infer_ids, infer_mode=False, reverse=is_prosody, prosody=pro)
            generated = generated.to(torch.float32)
            gen_part = generated[:, :ref_audio_len, :] if is_prosody else generated[:, ref_audio_len:, :]
            assert torch.isfinite(gen_part).all()
            gens[tag] = gen_part
            torchaudio.save(f"{out_dir}/{lang}_{tag}.wav", vocoder.decode(gen_part.permute(0, 2, 1)).cpu(), sr)
        ref_mel = batch["mel"][0][:, :ref_audio_len].unsqueeze(0)
        torchaudio.save(f"{out_dir}/{lang}_ref.wav", vocoder.decode(ref_mel).cpu(), sr)
    # the prompt half of a reverse sample must be the reference itself (sample() keeps cond where cond_mask is True)
    if "gen_control" in gens:
        print(f"[{lang}] mean|free - control| on generated mel = {(gens['gen_free'] - gens['gen_control']).abs().mean().item():.4f}, "
              f"mean|control - ref| = {(gens['gen_control'][0] - mel_spec[0][:ref_audio_len]).abs().mean().item():.4f}, "
              f"mean|free - ref| = {(gens['gen_free'][0] - mel_spec[0][:ref_audio_len]).abs().mean().item():.4f}")
print("wavs in", out_dir, sorted(os.listdir(out_dir)))
print("LOG_SAMPLES CHECK PASSED")
