import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from diffvs.checkpoints import resolve_checkpoint
from diffvs.legacy_inference import PaperCheckpoint, load_source


class ReleaseInferenceTests(unittest.TestCase):
    def test_hf_download_is_limited_to_requested_stage(self):
        with patch("diffvs.checkpoints.snapshot_download", return_value="/cache") as download:
            self.assertEqual(resolve_checkpoint("hf://Hyun-Jic/DiffVS/orion/stage2"),
                             Path("/cache/orion/stage2"))
        call = download.call_args.kwargs
        self.assertEqual(call["repo_id"], "Hyun-Jic/DiffVS")
        self.assertTrue(all(p.startswith("orion/stage2/") for p in call["allow_patterns"]))
        for value in ["hf://Hyun-Jic/DiffVS", "hf://Hyun-Jic/DiffVS/../stage2"]:
            with self.assertRaises(ValueError):
                resolve_checkpoint(value)

    def test_crop_preserves_pixels_and_uses_checkpoint_normalization(self):
        array = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.png"
            Image.fromarray(array).save(path)
            actual = load_source(path, {"input_size": 4, "he_mean": [127.5] * 3,
                                        "he_std": [127.5] * 3})
        expected = torch.from_numpy((array[2:6, 3:7].astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_one_step_uses_requested_marker_class_and_source_first(self):
        model = PaperCheckpoint.__new__(PaperCheckpoint)
        model.device = torch.device("cpu")
        model.stage = 2
        model.markers = ["A", "B"]
        model.metadata = {"latent_scale_factor": 1.0, "num_inference_steps": 1,
                          "timestep": 999, "unet_input_order": ["source", "target"],
                          "decoded_clip_range": [-1.0, 1.0]}
        model.context = torch.ones(1, 2, 4)
        captured = []
        def denoise(x, timestep, encoder_hidden_states, class_labels):
            captured.append((x.clone(), timestep, class_labels.clone()))
            return SimpleNamespace(sample=torch.ones(x.shape[0], 4, *x.shape[-2:]))
        class UNet:
            dtype = torch.float32
            __call__ = staticmethod(denoise)
        model.unet = UNet()
        model.vae = SimpleNamespace(
            encode=lambda x: SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: x[:, :1].repeat(1, 4, 1, 1))),
            decode=lambda x: SimpleNamespace(sample=x[:, :3]))
        model.scheduler = SimpleNamespace(config=SimpleNamespace(prediction_type="v_prediction"),
                                          alphas_cumprod=torch.zeros(1000))
        result = model.predict(torch.full((1, 3, 4, 4), 0.25), ["B"])
        self.assertEqual(tuple(result.shape), (1, 1, 4, 4))
        self.assertTrue(torch.equal(result, torch.zeros_like(result)))
        inputs, timestep, labels = captured[0]
        self.assertEqual(timestep, 999)
        torch.testing.assert_close(labels, torch.tensor([[0.0, 1.0]]))
        self.assertTrue((inputs[:, :4] == 0.25).all())
        self.assertTrue((inputs[:, 4:] == 0).all())
        with self.assertRaises(ValueError):
            model.predict(torch.zeros(1, 3, 4, 4), steps=50)


if __name__ == "__main__":
    unittest.main()
