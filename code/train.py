import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.checkpoint import checkpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg
from utils import get_column_normalizer, get_img_preprocessor, ModelObjectCallBack


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    tgt_emb = emb[:, n_preds:n_preds + ctx_len]  # (B, ctx_len, D)
    pred_emb = self.model.predict(ctx_emb, ctx_act)  # (B, ctx_len, D)

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    aux_loss = lambd * output["sigreg_loss"]

    reach_cfg = cfg.loss.get("reachability", None)
    if reach_cfg is not None and reach_cfg.get("enabled", False):
        margin = float(reach_cfg.get("margin", 0.1))
        negative_margin = float(reach_cfg.get("negative_margin", margin))

        goal_emb = emb[:, -1:, :]
        dists = (emb - goal_emb).pow(2).mean(dim=-1)

        # Expert trajectories should become monotonically closer to their
        # future goal in latent distance. This shapes latent geometry, not a
        # post-hoc planner head.
        temporal_gap = dists[:, :-1] - dists[:, 1:]
        reach_loss = torch.relu(margin - temporal_gap).mean()

        if emb.shape[0] > 1 and reach_cfg.get("mismatched_goal_negatives", True):
            perm = torch.randperm(emb.shape[0], device=emb.device)
            same = perm == torch.arange(emb.shape[0], device=emb.device)
            if same.any():
                perm[same] = (perm[same] + 1) % emb.shape[0]
            neg_goal = goal_emb[perm]
            pos_dist = dists[:, :-1]
            neg_dist = (emb[:, :-1] - neg_goal).pow(2).mean(dim=-1)
            neg_loss = torch.relu(negative_margin - (neg_dist - pos_dist)).mean()
            reach_loss = reach_loss + float(reach_cfg.get("negative_weight", 1.0)) * neg_loss
            output["reach_neg_loss"] = neg_loss

        output["reach_loss"] = reach_loss
        aux_loss = aux_loss + float(reach_cfg.get("weight", 1.0)) * reach_loss

    # Multi-step discounted prediction loss
    ms_cfg = cfg.loss.get("multistep", None)
    if ms_cfg is not None and ms_cfg.get("enabled", False):
        beta = ms_cfg.beta       # weight on teacher-forced loss
        gamma = ms_cfg.gamma     # discount factor
        K = ms_cfg.horizon       # rollout steps

        # Curriculum: linearly ramp K from 1 to horizon over warmup epochs
        curriculum_warmup = ms_cfg.get("curriculum_warmup", 0)
        if curriculum_warmup > 0 and hasattr(self, 'trainer') and self.trainer is not None:
            epoch = self.trainer.current_epoch
            if epoch < curriculum_warmup:
                K = 1 + int((ms_cfg.horizon - 1) * epoch / curriculum_warmup)
                K = max(1, min(K, ms_cfg.horizon))

        B, T, D = emb.shape
        K = min(K, T - 1)  # clamp to trajectory length

        if K > 0:
            # Random starting index: rollout from start_idx predicts
            # frames start_idx+1 through start_idx+K
            max_start = max(1, T - K)
            start_idx = torch.randint(0, max_start, (1,)).item()

            # Start with a single ground-truth frame, matching inference
            # behavior (eval world.history_size=1). The predictor window
            # grows from 1 to min(K+1, history_size) over the rollout.
            rollout_emb = emb[:, start_idx:start_idx + 1]      # (B, 1, D)
            rollout_act = act_emb[:, start_idx:start_idx + 1]   # (B, 1, A_emb)

            # Optionally block multi-step gradients from reaching the encoder
            if ms_cfg.get("detach_encoder", False):
                rollout_emb = rollout_emb.detach()

            HS = ms_cfg.get("history_size", ctx_len)  # predictor history window size
            use_grad_ckpt = ms_cfg.get("gradient_checkpointing", False)
            rollout_noise = ms_cfg.get("rollout_noise", 0.0)  # noise for robustness
            multi_loss = 0.0
            discount = 1.0

            for k in range(K):
                t = start_idx + k

                # Truncate to predictor's history window
                emb_window = rollout_emb[:, -HS:]
                act_window = rollout_act[:, -HS:]

                # Predict next embedding (gradient flows through the chain)
                if use_grad_ckpt:
                    pred = checkpoint(
                        self.model.predict, emb_window, act_window,
                        use_reentrant=False,
                    )[:, -1:]  # (B, 1, D)
                else:
                    pred = self.model.predict(emb_window, act_window)[:, -1:]  # (B, 1, D)

                # Target is ground-truth, stop-gradiented
                target = emb[:, t + 1:t + 2].detach()  # (B, 1, D)
                multi_loss = multi_loss + discount * (pred - target).pow(2).mean()
                discount *= gamma

                # Add noise to predictions before feeding back (robustness training)
                # Teaches the model to predict well from imperfect states
                if rollout_noise > 0.0 and stage == "fit":
                    pred = pred + rollout_noise * torch.randn_like(pred)

                # Grow the rollout buffer for the next step
                rollout_emb = torch.cat([rollout_emb, pred], dim=1)
                if t + 1 < T:
                    rollout_act = torch.cat(
                        [rollout_act, act_emb[:, t + 1:t + 2]], dim=1
                    )

            # Normalize by sum of discount weights
            normalizer = (
                (1 - gamma ** K) / (1 - gamma)
                if gamma < 1.0 else float(K)
            )
            multi_loss = multi_loss / normalizer

            output["multi_loss"] = multi_loss
            # beta-weighted prediction losses + auxiliary latent regularizers
            # (sigreg and optional reachability ranking are independent of beta).
            pred_combined = beta * output["pred_loss"] + (1 - beta) * multi_loss
            output["loss"] = pred_combined + aux_loss
        else:
            output["loss"] = output["pred_loss"] + aux_loss
    else:
        output["loss"] = output["pred_loss"] + aux_loss

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset = swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue

            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

            setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )

    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    predictor = ARPredictor(
        num_frames=cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **cfg.predictor,
    )

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    
    projector = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    world_model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
    )

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(), run_id)

    logger = False
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=run_dir / f"{cfg.output_model_name}_weights.ckpt",
    )

    manager()
    return


if __name__ == "__main__":
    run()
