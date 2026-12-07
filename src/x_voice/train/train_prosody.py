# Step5 training script: X-Voice Stage1 + word-level prosody control (Implemention/Step5_train.md).
# Differences from train.py: DiT gets prosody=cfg.prosody; dataset is load_dataset_prosody; experiment name.

import os
from importlib.resources import files

import hydra
from omegaconf import OmegaConf

from x_voice.model import CFM, Trainer
from x_voice.model.dataset_prosody import load_dataset_prosody
from x_voice.model.utils import get_tokenizer

os.chdir(str(files("x_voice").joinpath("../..")))  # change working directory to root of project (local editable)


@hydra.main(version_base="1.3", config_path=str(files("x_voice").joinpath("configs")), config_name=None)
def main(model_cfg):
    model_cls = hydra.utils.get_class(f"x_voice.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    tokenizer = model_cfg.model.tokenizer
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
    lang_drop_prob = model_cfg.model.lang_drop_prob
    cond_drop_prob = model_cfg.model.cond_drop_prob

    exp_name = f"{model_cfg.model.name}_{mel_spec_type}_{model_cfg.model.tokenizer}_LEMAS_prosody"
    wandb_resume_id = None

    # set text tokenizer
    if tokenizer != "custom":
        tokenizer_path = model_cfg.datasets.name
    else:
        tokenizer_path = model_cfg.model.tokenizer_path
    vocab_char_map, vocab_size = get_tokenizer(tokenizer_path, tokenizer)

    # set model
    model = CFM(
        transformer=model_cls(**model_arc, text_num_embeds=vocab_size, mel_dim=model_cfg.model.mel_spec.n_mel_channels,
                              prosody=OmegaConf.to_container(model_cfg.prosody, resolve=True)),
        tokenizer=tokenizer,
        mel_spec_kwargs=model_cfg.model.mel_spec,
        vocab_char_map=vocab_char_map,
        lang_drop_prob=lang_drop_prob,
        cond_drop_prob=cond_drop_prob,
    )
    pretrained_path = model_cfg.ckpts.get("pretrained_path", None)
    freeze_update = model_cfg.ckpts.get("freeze_update", None)
    continue_training = model_cfg.ckpts.get("continue_training", None)

    # init trainer
    trainer = Trainer(
        model,
        epochs=model_cfg.optim.epochs,
        learning_rate=model_cfg.optim.learning_rate,
        num_warmup_updates=model_cfg.optim.num_warmup_updates,
        save_per_updates=model_cfg.ckpts.save_per_updates,
        keep_last_n_checkpoints=model_cfg.ckpts.keep_last_n_checkpoints,
        checkpoint_path=str(files("x_voice").joinpath(f"../../{model_cfg.ckpts.save_dir}")),
        batch_size_per_gpu=model_cfg.datasets.batch_size_per_gpu,
        batch_size_type=model_cfg.datasets.batch_size_type,
        max_samples=model_cfg.datasets.max_samples,
        grad_accumulation_steps=model_cfg.optim.grad_accumulation_steps,
        max_grad_norm=model_cfg.optim.max_grad_norm,
        logger=model_cfg.ckpts.logger,
        wandb_project="CFM-TTS",
        wandb_run_name=exp_name,
        wandb_resume_id=wandb_resume_id,
        last_per_updates=model_cfg.ckpts.last_per_updates,
        log_samples=model_cfg.ckpts.log_samples,
        bnb_optimizer=model_cfg.optim.bnb_optimizer,
        mel_spec_type=mel_spec_type,
        is_local_vocoder=model_cfg.model.vocoder.is_local,
        local_vocoder_path=model_cfg.model.vocoder.local_path,
        model_cfg_dict=OmegaConf.to_container(model_cfg, resolve=True),
        pretrained_path=pretrained_path,
        freeze_update=freeze_update,
        continue_training=continue_training,
    )

    train_dataset = load_dataset_prosody(
        model_cfg.datasets.prosody_root, list(model_cfg.datasets.langs), mel_spec_kwargs=model_cfg.model.mel_spec,
        drop_single_unit=(model_cfg.prosody.get("single_unit", "full_mask") == "drop"),
    )
    trainer.train(
        train_dataset,
        num_workers=model_cfg.datasets.num_workers,
        resumable_with_seed=666,  # seed for shuffling dataset
    )


if __name__ == "__main__":
    main()
