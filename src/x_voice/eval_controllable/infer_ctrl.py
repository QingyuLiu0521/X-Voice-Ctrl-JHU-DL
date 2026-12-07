# coding=utf-8
"""
Step6 §5 (= Step5 §6 step 5b): end-to-end controllable inference for the benchmark.

  partition(target) -> gen units (values from attrs/gt.jsonl, given flags from the spec)
  prompt_units_from_audio(prompt, MMS-FA word times) -> prompt units (given: all, or none in Free mode)
  build_sequence -> build_inference_prosody -> CFM.sample(reverse=True, duration = prompt + GT frames) -> vocos

Systems:
  xvoice         : X-Voice s1 ckpt in the prosody-enabled model, prosody=None (exactly the original model; alpha is
                   not even used). Same inference settings as ours -> differences come only from the weights.
  ours           : a Step5 ckpt (--ckpt), with the given spec (free / full / sparse).
  vocoder_recon  : GT wav -> 24 kHz mel -> vocos (no TTS model).
Inference settings = X-Voice Stage1 eval (Step6 §5, E11): Euler nfe 16, decoupled CFG (w_A 2.5, w_L 4.0), square
schedule decay 0.6, sway -1, seed 0, post_processing; reference audio handled as eval/utils_eval.py
get_inference_prompt (rms -> 0.1 if quieter, resample to 24 kHz) and the output rescaled back the same way.
Text: the raw testset text is used for everything (no TextNormalizer; the 5-language testset has no digits, 1114).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torchaudio
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
XV = os.path.dirname(HERE)
SRC = os.path.dirname(XV)
REPO = os.path.dirname(SRC)
sys.path.insert(0, os.path.join(XV, "prosody_data"))
sys.path.insert(0, SRC)

TARGET_RMS = 0.1
KEYS = ("D", "B", "P", "L")


def build_model(cfg_path, ckpt, device):
    from hydra.utils import get_class
    from x_voice.model import CFM
    from x_voice.model.utils import get_tokenizer
    mc = OmegaConf.load(cfg_path)
    model_cls = get_class(f"x_voice.model.{mc.model.backbone}")
    vocab_char_map, vocab_size = get_tokenizer(mc.datasets.name, mc.model.tokenizer)
    model = CFM(
        transformer=model_cls(**mc.model.arch, text_num_embeds=vocab_size, mel_dim=mc.model.mel_spec.n_mel_channels,
                              prosody=OmegaConf.to_container(mc.prosody, resolve=True)),
        tokenizer=mc.model.tokenizer, mel_spec_kwargs=mc.model.mel_spec, odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_char_map,
    ).to(device)
    # dtype rule of infer/utils_infer.py load_checkpoint: fp16 on GPUs with compute capability >= 7, else fp32
    dtype = torch.float16 if "cuda" in device and torch.cuda.get_device_properties(device).major >= 7 else torch.float32
    model = model.to(dtype)
    if ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = {"ema_model_state_dict": load_file(ckpt, device=device)}
    else:
        sd = torch.load(ckpt, map_location=device, weights_only=True)
    sd = {k.replace("ema_model.", ""): v for k, v in sd["ema_model_state_dict"].items() if k not in ("initted", "step")}
    for k in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        sd.pop(k, None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Step7 §4.4: an X-Voice s1 ckpt (no prosody keys) may leave prosody_embed.* missing; an Ours ckpt must match the
    # --config key-for-key. Otherwise a gated model loading a no-gate ckpt keeps alpha=0 and silently disables control.
    ckpt_has_prosody = any("prosody_embed" in k for k in sd)
    bad_missing = [k for k in missing if ckpt_has_prosody or "prosody_embed" not in k]
    assert not bad_missing and not unexpected, (f"missing={bad_missing[:5]} unexpected={unexpected[:5]} "
                                                "(prosody gate mismatch? check --config prosody.use_gate against the ckpt)")
    print(f"loaded {ckpt}: {len(sd)} tensors, missing (prosody only) = {len(missing)}, dtype={dtype}", flush=True)
    model.eval()
    return model, dtype


def load_ref(path, sr_target):
    a, sr = torchaudio.load(path)
    rms = torch.sqrt(torch.mean(torch.square(a)))
    if rms < TARGET_RMS:
        a = a * TARGET_RMS / rms
    if sr != sr_target:
        a = torchaudio.transforms.Resample(sr, sr_target)(a)
    return a, float(rms)


def gen_part(iu, txt, lang, tok, vocab, gt_units, gen_given):
    part = iu.gen_units(txt, lang, tok, vocab, None)
    assert len(part["units"]) == len(gt_units) == len(gen_given), "unit count mismatch with GT attrs"
    for u, g, gg, out in zip(gt_units, part["groups"], gen_given, part["units"]):
        assert (u["t0"], u["t1"]) == (g["t0"], g["t1"])
        out.update(D=u["D_s"], B=u["B_s"], P=u["P"], L=u["L"])
    part["given"] = [dict(gg) for gg in gen_given]
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["xvoice", "ours", "vocoder_recon"], required=True)
    ap.add_argument("--mode", choices=["free", "full", "sparse"], default="free")
    ap.add_argument("--ckpt", default=f"{REPO}/ckpts/XVoice_Base_Stage1/model_600000.safetensors")
    ap.add_argument("--config", default=f"{XV}/configs/XVoice_Prosody_S1.yaml")
    ap.add_argument("--bench", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/benchmark")
    ap.add_argument("--spec", default=None, help="default: <bench>/specs/spec_<mode>_seed0.json")
    ap.add_argument("--out", required=True, help="output dir; wavs go to <out>/<lang>/<utt>.wav")
    ap.add_argument("--langs", default="zh,en,es,de,fr")
    ap.add_argument("--limit", type=int, default=0, help="per language (smoke)")
    ap.add_argument("--nfe", type=int, default=16)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--cfg2", type=float, default=4.0)
    ap.add_argument("--no-layered", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.chdir(REPO)  # get_tokenizer / vocoder paths are relative to the repo root (as eval_infer_batch.py)
    B = a.bench
    langs = a.langs.split(",")
    items = {}
    for part in ("prompt", "gt"):
        for l in open(f"{B}/lists/test_{part}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            items.setdefault(r["id"], {})[part] = r
    if a.system == "vocoder_recon":  # needs no spec: every testset item
        spec = {i: None for i in items}
    else:
        spec = json.load(open(a.spec or f"{B}/specs/spec_{a.mode}_seed0.json"))["items"]
    ids = [i for i in sorted(spec) if i.split("/")[0] in langs]
    if a.limit:
        per = {}
        ids = [i for i in ids if per.setdefault(i.split("/")[0], []).append(i) or len(per[i.split("/")[0]]) <= a.limit]
    print(f"system={a.system} mode={a.mode} device={a.device} items={len(ids)}", flush=True)
    if a.device.startswith("cuda"):
        print("gpu:", torch.cuda.get_device_name(0), flush=True)
    meta = {k: v for k, v in vars(a).items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump(meta, open(f"{a.out}/infer_args.json", "w"), indent=1)

    from x_voice.infer.utils_infer import load_vocoder, audio_post_processing
    vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path="my_vocoder/vocos-mel-24khz", device=a.device)
    if a.system == "vocoder_recon":
        from x_voice.model.modules import MelSpec
        mel = MelSpec(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000,
                      mel_spec_type="vocos").to(a.device)
        for uid in ids:
            lang, utt = uid.split("/")
            op = f"{a.out}/{lang}/{utt}.wav"
            if os.path.exists(op):
                continue
            os.makedirs(os.path.dirname(op), exist_ok=True)
            g, sr = torchaudio.load(items[uid]["gt"]["wav"])
            if sr != 24000:
                g = torchaudio.transforms.Resample(sr, 24000)(g)
            with torch.inference_mode():
                w = vocoder.decode(mel(g.to(a.device))).cpu()
            torchaudio.save(op, w, 24000)
        print("DONE", flush=True)
        return

    import infer_units as iu
    from x_voice.model.prosody import ProsodyConfig, build_inference_prosody
    from x_voice.model.utils import list_list_to_idx  # noqa: F401  (sample() handles list-of-list text)
    model, dtype = build_model(a.config, a.ckpt, a.device)
    pcfg = ProsodyConfig.from_dict(OmegaConf.to_container(OmegaConf.load(a.config).prosody, resolve=True))
    lang_to_id = model.transformer.lang_to_id
    vocab = iu.load_vocab()
    toks = {}
    gt_attr = {json.loads(l)["id"]: json.loads(l) for l in open(f"{B}/attrs/gt.jsonl", encoding="utf-8")}
    pr_align = {json.loads(l)["id"]: json.loads(l) for l in open(f"{B}/align/prompt.jsonl", encoding="utf-8")}
    t0 = time.time()
    log = open(f"{a.out}/infer_log.jsonl", "a", encoding="utf-8")
    for n, uid in enumerate(ids):
        lang, utt = uid.split("/")
        op = f"{a.out}/{lang}/{utt}.wav"
        if os.path.exists(op):
            continue
        os.makedirs(os.path.dirname(op), exist_ok=True)
        if lang not in toks:
            toks[lang] = iu.Tok(lang)
        tok = toks[lang]
        it_p, it_g, sp = items[uid]["prompt"], items[uid]["gt"], spec[uid]
        gen = gen_part(iu, it_g["text"], lang, tok, vocab, gt_attr[uid]["units"], sp["gen_given"])
        ref_wav, ref_sr = torchaudio.load(it_p["wav"])
        wt = [(w["start"], w["end"]) for w in pr_align[uid]["words"]]
        prm = iu.prompt_units_from_audio(it_p["text"], lang, tok, vocab, ref_wav.mean(0).numpy(), ref_sr, wt)
        if sp["prompt"] == "none":
            prm["given"] = [{k: 0 for k in KEYS} for _ in prm["units"]]
        text_ipa, unit, given, nt = iu.build_sequence(gen, prm, vocab)
        tokens = iu.au.full_tokens(text_ipa, vocab)
        assert len(tokens) == nt
        prosody = None
        if a.system == "ours":
            prosody = build_inference_prosody([unit], nt, pcfg, a.device, given=[given])
        ref, ref_rms = load_ref(it_p["wav"], 24000)
        gt, gsr = torchaudio.load(it_g["wav"])
        if gsr != 24000:
            gt = torchaudio.transforms.Resample(gsr, 24000)(gt)
        with torch.inference_mode():
            ref_len = model.mel_spec(ref.to(a.device)).shape[-1]
            gt_len = model.mel_spec(gt.to(a.device)).shape[-1]
            total = ref_len + gt_len
            lid = lang_to_id.get(lang, len(lang_to_id))
            lang_ids = torch.full((1, nt), lid, dtype=torch.long, device=a.device)
            generated, _ = model.sample(
                cond=ref.to(a.device), text=[tokens], duration=torch.tensor([total], device=a.device),
                lens=torch.tensor([ref_len], device=a.device), steps=a.nfe, cfg_strength=a.cfg,
                sway_sampling_coef=-1.0, seed=a.seed, language_ids=lang_ids, cfg_schedule="square",
                cfg_decay_time=0.6, reverse=True, cfg_strength2=a.cfg2, layered=not a.no_layered,
                infer_mode=(dtype != torch.float32), prosody=prosody,
            )
            generated = audio_post_processing(generated, threshold=2.5, limit=3.5)
            g = generated[0, : total - ref_len, :].unsqueeze(0).permute(0, 2, 1).to(torch.float32)
            w = vocoder.decode(g).cpu()
        if ref_rms < TARGET_RMS:
            w = w * ref_rms / TARGET_RMS
        torchaudio.save(op, w, 24000)
        log.write(json.dumps({"id": uid, "ref_len": int(ref_len), "gt_len": int(gt_len), "nt": nt,
                              "n_given": {k: int(sum(given[k])) for k in KEYS}}) + "\n")
        if (n + 1) % 50 == 0:
            log.flush()
            print(f"{n + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
