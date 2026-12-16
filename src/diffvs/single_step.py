"""Shared single-step (Diffusion-FT) prediction used by Stage-2 training and inference.

Stage 2 follows Diffusion-FT (Garcia et al., 2025): the target latent slot of the
UNet input is filled with zeros, the UNet runs once at a fixed timestep (999),
and the clean latent is recovered from the model output. Training and inference
must use exactly this rule; any noise (or any information from the target) in
the target slot at training time creates a train/test mismatch.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

DEFAULT_TIMESTEP = 999
STAGE2_CONFIG_NAME = "stage2_config.json"


def predict_x0(scheduler, latents: torch.Tensor, model_prediction: torch.Tensor,
               timesteps: torch.Tensor) -> torch.Tensor:
    """Convert an epsilon / v / sample prediction to a clean latent prediction."""
    alphas = scheduler.alphas_cumprod.to(device=latents.device, dtype=latents.dtype)
    alpha_t = alphas[timesteps].view(-1, 1, 1, 1)
    beta_t = 1.0 - alpha_t
    prediction_type = scheduler.config.prediction_type
    if prediction_type == "epsilon":
        return (latents - beta_t.sqrt() * model_prediction) / alpha_t.sqrt()
    if prediction_type == "v_prediction":
        return alpha_t.sqrt() * latents - beta_t.sqrt() * model_prediction
    if prediction_type == "sample":
        return model_prediction
    raise ValueError(f"Unsupported prediction type: {prediction_type}")


def single_step_latents(unet, scheduler, source_latents: torch.Tensor, context: torch.Tensor,
                        timestep: int = DEFAULT_TIMESTEP) -> torch.Tensor:
    """One Diffusion-FT prediction: zeros in the target slot, fixed timestep, x0 recovery.

    The latent concatenation order is [target, source], as in Stage 1.
    """
    zeros = torch.zeros_like(source_latents)
    timesteps = torch.full((source_latents.shape[0],), int(timestep),
                           device=source_latents.device, dtype=torch.long)
    model_input = torch.cat([zeros, source_latents], dim=1)
    model_prediction = unet(model_input, timesteps, encoder_hidden_states=context,
                            return_dict=False)[0]
    return predict_x0(scheduler, zeros, model_prediction, timesteps)


def load_stage2_timestep(checkpoint_dir: Path) -> int:
    """Read the training timestep saved with a Stage-2 checkpoint (default 999)."""
    for path in (Path(checkpoint_dir) / STAGE2_CONFIG_NAME, Path(checkpoint_dir).parent / "config.json"):
        if path.exists():
            config = json.loads(path.read_text())
            value = config.get("single_step_timestep", config.get("timestep"))
            if value is not None:
                return int(value)
    return DEFAULT_TIMESTEP
