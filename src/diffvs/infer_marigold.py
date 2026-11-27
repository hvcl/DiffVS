"""Multi-step inference for the original DiffVS Stage-1 paper checkpoint."""
from .infer_diffusion_ft import main

if __name__ == "__main__":
    main(stage=1)
