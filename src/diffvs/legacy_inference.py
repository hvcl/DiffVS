"""Inference for the paper's projection-class UNet checkpoints.

The metadata travels with the weights: marker order and preprocessing must not
be inferred from the newer learnable-token training defaults.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from torch.nn import functional as F
from transformers import CLIPTextModel, CLIPTokenizer


class PaperCheckpoint:
    def __init__(self, checkpoint_dir: Path, pretrained_model: str | None = None,
                 device: str | torch.device = "cuda") -> None:
        self.device = torch.device(device)
        self.metadata = json.loads((checkpoint_dir / "conditioning.json").read_text())
        self.markers = json.loads((checkpoint_dir / "markers.json").read_text())["markers"]
        self.stage = int(self.metadata["stage"])
        base = pretrained_model or self.metadata["base_model"]
        self.unet = UNet2DConditionModel.from_pretrained(checkpoint_dir / "unet").to(self.device).eval()
        if self.unet.config.class_embed_type != "projection":
            raise ValueError("Expected a projection-class checkpoint.")
        if self.unet.config.projection_class_embeddings_input_dim != len(self.markers):
            raise ValueError("Marker count does not match the UNet's class projection input.")
        self.vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(self.device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(
            base, subfolder="scheduler", **self.metadata.get("scheduler_overrides", {}))
        tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(self.device).eval()
        tokens = tokenizer("", padding=self.metadata["text_padding"],
                           max_length=tokenizer.model_max_length,
                           truncation=True, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            self.context = text_encoder(tokens)[0]
        del text_encoder

    @torch.inference_mode()
    def predict(self, rgb: torch.Tensor, markers: list[str] | None = None,
                steps: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        """Return B x markers x H x W float32 processed intensities in [0, 1]."""
        names = self.markers if markers is None else markers
        if not names or len(set(names)) != len(names) or any(n not in self.markers for n in names):
            raise ValueError("Select unique marker names from markers.json.")
        rgb = rgb.to(self.device, dtype=self.unet.dtype)
        source = self.vae.encode(rgb).latent_dist.mode() * self.metadata["latent_scale_factor"]
        if self.stage == 2 and steps not in (None, 1):
            raise ValueError("Diffusion-FT uses exactly one fixed-timestep prediction; use Stage 1 for multi-step inference.")
        count = steps if steps is not None else self.metadata["num_inference_steps"]
        if count <= 0:
            raise ValueError("num_inference_steps must be positive.")
        outputs = []
        for name in names:
            ids = torch.full((rgb.shape[0],), self.markers.index(name), device=self.device)
            labels = F.one_hot(ids, len(self.markers)).to(dtype=self.unet.dtype)
            context = self.context.expand(rgb.shape[0], -1, -1)
            if self.stage == 1:
                latents = torch.randn(source.shape, device=self.device, dtype=source.dtype, generator=generator)
                self.scheduler.set_timesteps(count, device=self.device)
                for timestep in self.scheduler.timesteps:
                    model_input = self._model_input(source, latents)
                    pred = self.unet(model_input, timestep, encoder_hidden_states=context,
                                     class_labels=labels).sample
                    latents = self.scheduler.step(pred, timestep, latents, eta=0.0).prev_sample
            else:
                latents = torch.zeros_like(source)
                timestep = int(self.metadata["timestep"])
                pred = self.unet(self._model_input(source, latents), timestep,
                                 encoder_hidden_states=context, class_labels=labels).sample
                alpha = self.scheduler.alphas_cumprod[timestep].to(device=self.device, dtype=pred.dtype)
                if self.scheduler.config.prediction_type == "v_prediction":
                    latents = alpha.sqrt() * latents - (1 - alpha).sqrt() * pred
                elif self.scheduler.config.prediction_type == "epsilon":
                    latents = (latents - (1 - alpha).sqrt() * pred) / alpha.sqrt()
                elif self.scheduler.config.prediction_type == "sample":
                    latents = pred
                else:
                    raise ValueError("Unsupported scheduler prediction_type.")
            decoded = self.vae.decode(latents / self.metadata["latent_scale_factor"]).sample
            # Average decoded RGB before clipping (clipping each color first differs).
            gray = decoded.mean(dim=1)
            low, high = self.metadata["decoded_clip_range"]
            outputs.append((gray.clamp(low, high) - low) / (high - low))
        return torch.stack(outputs, dim=1).float()

    def _model_input(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        order = self.metadata["unet_input_order"]
        if order == ["source", "target"]:
            return torch.cat([source, target], dim=1)
        if order == ["target", "source"]:
            return torch.cat([target, source], dim=1)
        raise ValueError(f"Unsupported latent concatenation order: {order}")


def load_source(path: Path, metadata: dict) -> torch.Tensor:
    """Apply the original center crop and H&E normalization, without resizing."""
    image = Image.open(path).convert("RGB")
    size = int(metadata["input_size"])
    width, height = image.size
    if width < size or height < size:
        raise ValueError(f"Image must be at least {size}x{size}: {path}")
    left, top = (width - size) // 2, (height - size) // 2
    array = np.asarray(image.crop((left, top, left + size, top + size))).astype(np.float32)
    mean = np.asarray(metadata["he_mean"], dtype=np.float32)
    std = np.asarray(metadata["he_std"], dtype=np.float32)
    return torch.from_numpy(((array - mean) / std).copy()).permute(2, 0, 1)


def run_inference(args) -> None:
    if args.dataset != "orion":
        raise ValueError("The released paper projection-class package currently contains ORION weights only.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PaperCheckpoint(Path(args.checkpoint_dir), args.pretrained_model, device)
    if model.stage != args.stage:
        raise ValueError(f"Use the Stage-{model.stage} inference entry point for this checkpoint.")
    if args.image_size != model.metadata["input_size"]:
        raise ValueError("image_size must match conditioning.json for the paper checkpoint.")
    if args.eta != 0:
        raise ValueError("The released inference protocol uses eta=0.")
    root = Path(args.dataset_root)
    df = pd.read_csv(root / f"{args.split}_dataframe.csv")
    if args.max_rows is not None and args.max_rows >= 0:
        df = df.head(args.max_rows)
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    output = Path(args.output_dir)
    (output / "if_tiff").mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    rows = []
    for start in range(0, len(df), args.batch_size):
        paths = [Path(v) if Path(v).is_absolute() else root / v
                 for v in df.iloc[start:start + args.batch_size]["image_path"]]
        rgb = torch.stack([load_source(p, model.metadata) for p in paths])
        predictions = model.predict(rgb, args.markers, args.num_inference_steps, generator).cpu().numpy()
        for path, prediction in zip(paths, predictions):
            dest = output / "if_tiff" / f"{path.stem}.tiff"
            tifffile.imwrite(dest, prediction, photometric="minisblack", metadata={"axes": "CYX"})
            rows.append({"source_path": str(path), "prediction_path": str(dest),
                         "markers": args.markers or model.markers})
    (output / "inference_manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
