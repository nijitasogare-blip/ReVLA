"""Optional CPU tensor smoke; no pretrained weights, network, simulator or GPU."""

import importlib.util
import unittest

import numpy as np

from revla.intervention import Mode, apply, projector_bridge


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
class Bridge(unittest.TestCase):
    def test_numpy_parity_and_cleanup(self):
        import torch

        z = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        h = torch.tensor(z, device="cpu")[None]
        projector = torch.nn.Identity().eval()

        def fn(x):
            return x + x.new_tensor([[[0.5, 0.0], [-0.5, 0.0]]])

        for mode in (
            Mode("off"),
            Mode("always"),
            Mode("token", 0.5),
            Mode("pooled", 0.5),
            Mode("pooled", 0.0),
        ):
            rows = []
            with projector_bridge(
                projector, mode, fn if mode.enabled else None, lambda x, y, r: rows.append(r)
            ):
                y = projector(h)
            cpu, record = apply(
                mode,
                z,
                (lambda a: a + np.array([[0.5, 0.0], [-0.5, 0.0]])) if mode.enabled else None,
            )
            np.testing.assert_array_equal(y[0].numpy(), cpu)
            self.assertEqual(rows, [record])
            self.assertIs(projector(h), h)
            self.assertEqual(len(rows), 1)

    def test_remove_hook_even_on_error(self):
        import torch

        p = torch.nn.Identity().eval()
        x = torch.ones((1, 2, 2), device="cpu")
        with self.assertRaises(ValueError):
            with projector_bridge(p, Mode("always"), lambda a: a * float("nan"), lambda *_: None):
                p(x)
        self.assertIs(p(x), x)


if __name__ == "__main__":
    unittest.main(verbosity=2)
