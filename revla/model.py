"""Residual MLP and strict checkpoint loading."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .intervention import require

CORRECTOR_DIM = 4096
CORRECTOR_HIDDEN = 512
CORRECTOR_ARCH = "mlp"


class ResidualCorrector(nn.Module):
    """Shared token-wise MLP. The forward result already includes the input."""

    def __init__(self, dim: int = CORRECTOR_DIM, hidden: int = CORRECTOR_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


def load_corrector(path, *, dim=CORRECTOR_DIM, hidden=CORRECTOR_HIDDEN, device="cpu"):
    """Read a local SafeTensors state dict or trusted legacy MLP checkpoint."""
    path = Path(path)
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    elif path.suffix == ".pt":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        require(
            isinstance(checkpoint, dict)
            and checkpoint.get("arch") == CORRECTOR_ARCH
            and checkpoint.get("hidden") == hidden,
            "unsupported checkpoint or hidden width",
        )
        state = checkpoint.get("state_dict")
    else:
        raise ValueError("expected .safetensors or .pt")
    model = ResidualCorrector(dim, hidden)
    expected = model.state_dict()
    require(isinstance(state, dict) and state.keys() == expected.keys(), "unexpected parameters")
    for key, ref in expected.items():
        t = state[key]
        require(
            torch.is_tensor(t)
            and t.is_floating_point()
            and t.shape == ref.shape
            and bool(torch.isfinite(t.float()).all()),
            f"invalid tensor: {key}",
        )
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)
