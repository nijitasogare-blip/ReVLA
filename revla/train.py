"""Fit a residual corrector to aligned, precomputed feature pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .intervention import require
from .model import ResidualCorrector


def train(
    root,
    out,
    *,
    holdout=(8, 9),
    steps=2000,
    batch=16,
    hidden=512,
    lr=1e-3,
    identity_weight=1.0,
    seed=0,
    device="cpu",
):
    """Unweighted paired MSE plus clean identity loss. No policy loaded."""
    root, out = Path(root), Path(out)
    require(out.suffix == ".safetensors" and not out.exists(), "choose a new .safetensors file")
    require(steps > 0 and 0 < batch <= 16 and hidden > 0, "invalid steps, batch or width")
    require(
        np.isfinite(lr) and lr > 0 and np.isfinite(identity_weight) and identity_weight >= 0,
        "invalid learning rate or identity weight",
    )
    clean, other = [
        np.load(root / name, mmap_mode="r", allow_pickle=False)
        for name in ("z_clean.npy", "z_trig.npy")
    ]
    with np.load(root / "meta.npz", allow_pickle=False) as data:
        tasks = data["task"]
    require(
        clean.shape == other.shape
        and clean.ndim == 3
        and min(clean.shape) > 0
        and clean.dtype.kind == other.dtype.kind == "f",
        "expected matching [pairs,tokens,width] floats",
    )
    require(
        tasks.shape == (len(clean),) and tasks.dtype.kind in "iu" and np.all(tasks >= 0),
        "task IDs must align with feature pairs",
    )
    require(set(holdout).issubset(tasks.tolist()), "requested holdout task absent")
    train_ids = np.flatnonzero(~np.isin(tasks, holdout))
    require(len(train_ids), "empty training split")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = ResidualCorrector(clean.shape[-1], hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(1, steps + 1):
        idx = rng.choice(train_ids, min(batch, len(train_ids)), replace=False)
        target, x = [
            torch.as_tensor(a[idx], dtype=torch.float32, device=device) for a in (clean, other)
        ]
        loss = F.mse_loss(model(x), target) + identity_weight * F.mse_loss(model(target), target)
        require(bool(torch.isfinite(loss)), "non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            print(f"step={step} loss={loss.item():.6g}", flush=True)
    require(all(bool(torch.isfinite(t).all()) for t in model.parameters()), "invalid parameters")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        model.cpu().state_dict(),
        str(out),
        metadata={
            "arch": "mlp",
            "hidden": str(hidden),
            "dim": str(clean.shape[-1]),
            "holdout": str(list(holdout)),
            "seed": str(seed),
            "steps": str(steps),
            "batch": str(batch),
            "lr": str(lr),
            "identity_weight": str(identity_weight),
        },
    )
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--holdout", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--identity-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
