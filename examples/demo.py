"""CPU example: train on synthetic pairs, calibrate on separate data and gate one query."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from revla import Mode, load_corrector, projector_bridge, weighted95
from revla.train import train


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)

    def sample(n):
        return rng.standard_normal((n, 8, 16), dtype=np.float32)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        clean = sample(40)
        np.save(root / "z_clean.npy", clean)
        np.save(root / "z_trig.npy", clean + 0.25)
        np.savez(root / "meta.npz", task=np.arange(len(clean)) % 10)
        path = root / "demo.safetensors"
        train(root, path, steps=60, hidden=8)
        corrector = load_corrector(path, dim=16, hidden=8)
    projector = torch.nn.Identity().eval()

    def run(query, mode):
        rows = []
        with projector_bridge(
            projector, mode, corrector, lambda before, after, row: rows.append(row)
        ):
            projector(torch.from_numpy(query))
        return rows[0]

    # The dummy projector is stateless; discard outputs when collecting calibration scores.
    episodes = [
        [run(sample(1), Mode("always"))["pooled"] for _ in range(n)] for n in (15, 17, 19, 23)
    ]
    cal = weighted95(episodes, tasks=[0, 0, 1, 1])
    print("Synthetic calibration:", cal)
    print("New query:", run(sample(1) + 0.25, Mode("pooled", cal["threshold"])))


if __name__ == "__main__":
    main()
