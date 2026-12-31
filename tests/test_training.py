import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from revla import ResidualCorrector, load_corrector
from revla.train import train


class Training(unittest.TestCase):
    def test_holdout_and_roundtrip(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            clean = np.ones((4, 3, 4), np.float32)
            clean[2:] = np.nan  # Reading held-out rows in a gradient step would fail.
            np.save(p / "z_clean.npy", clean)
            np.save(p / "z_trig.npy", clean + 0.3)
            np.savez(p / "meta.npz", task=[0, 1, 8, 9])
            path = p / "mini.safetensors"
            model = train(p, path, steps=2, batch=2, hidden=2)
            loaded = load_corrector(path, dim=4, hidden=2)
            self.assertFalse(loaded.training)
            x = torch.ones(1, 3, 4)
            torch.testing.assert_close(model(x), loaded(x))
            with self.assertRaises(ValueError):
                load_corrector(path, dim=5, hidden=2)
            with self.assertRaises(ValueError):
                train(p, path, steps=1)

    def test_legacy_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            model = ResidualCorrector(4, 2)
            ck = {"arch": "mlp", "hidden": 2, "state_dict": model.state_dict()}
            torch.save(ck, path)
            x = torch.randn(3, 4)
            torch.testing.assert_close(load_corrector(path, dim=4, hidden=2)(x), model(x))
            ck["state_dict"]["net.0.bias"][0] = float("inf")
            torch.save(ck, path)
            with self.assertRaises(ValueError):
                load_corrector(path, dim=4, hidden=2)
