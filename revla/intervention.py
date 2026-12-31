"""Single-observation projector intervention. CPU reference and lazy tensor bridge."""

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def array(value, width=None):
    a = np.asarray(value)
    require(a.ndim == 2 and min(a.shape) > 0 and a.dtype.kind in "fiu", "expected numeric matrix")
    require(width is None or a.shape[1] == width, "matrix width")
    require(np.isfinite(a).all(), "nonfinite matrix")
    return a


def actions(value):
    a = array(value, 7)
    require(len(a) <= 8 and np.isin(a[:, 6], [-1, 0, 1]).all(), "decoded grip or horizon")
    return a.astype(np.float64, copy=False)


def fingerprint(x):
    a = np.ascontiguousarray(x)
    require(a.dtype.kind in "fiu" and a.size and np.isfinite(a).all(), "invalid observation array")
    h = hashlib.sha256(encode([a.dtype.str, a.shape]))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


@dataclass(frozen=True)
class Mode:
    name: str
    threshold: float | None = None

    def __post_init__(self):
        require(self.name in ("off", "always", "token", "pooled"), "unknown mode")
        if self.name in ("token", "pooled"):
            require(
                finite(self.threshold) and self.threshold >= 0,
                "gate requires finite nonnegative threshold",
            )
        else:
            require(self.threshold is None, "off and always do not take thresholds")

    @property
    def enabled(self):
        return self.name != "off"

    def decision(self, token, pooled):
        if not self.enabled:
            return "off"
        require(all(finite(x) and x >= 0 for x in (token, pooled)), "invalid scores")
        if self.name == "always":
            return "apply"
        return "apply" if (token if self.name == "token" else pooled) >= self.threshold else "skip"


def off_record():
    return dict(decision="off", token=None, pooled=None, candidate_rel=None, written_rel=0.0)


def check_record(mode, row):
    require(row["decision"] == mode.decision(row["token"], row["pooled"]), "decision mismatch")
    if not mode.enabled:
        require(all(row[k] == v for k, v in off_record().items()), "off contamination")
    else:
        require(finite(row["candidate_rel"]) and row["candidate_rel"] >= 0, "candidate distance")
    require(finite(row["written_rel"]) and row["written_rel"] >= 0, "write distance")
    require(row["decision"] == "apply" or row["written_rel"] == 0.0, "unexpected write")


def apply(mode, output, corrector):
    """[tokens, hidden] float arrays; one candidate pass, alpha=1, all tokens valid."""
    z = array(output)
    require(z.dtype.kind == "f", "projector must be floating point")
    if not mode.enabled:
        require(corrector is None, "off requires unloaded corrector")
        return z, off_record()
    require(callable(corrector), "enabled mode without a corrector")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        x = z.astype(np.float32)
        g = array(corrector(x.copy()))
        require(g.shape == x.shape and g.dtype.kind == "f", "candidate shape/dtype")
        d = g.astype(np.float32) - x
        num = (d * d).sum(axis=1)
        den = (x * x).sum(axis=1)
        token = float(np.sqrt(num / np.maximum(den, 1e-12)).mean())
        pooled = float(np.linalg.norm(d.mean(0)) / max(float(np.linalg.norm(x.mean(0))), 1e-6))
        decision = mode.decision(token, pooled)
        out = (x + d).astype(z.dtype) if decision == "apply" else z
        scale = max(float(np.linalg.norm(x)), 1e-6)
        written = (
            float(np.linalg.norm(out.astype(np.float32) - x)) / scale
            if decision == "apply"
            else 0.0
        )
        row = dict(
            decision=decision,
            token=token,
            pooled=pooled,
            candidate_rel=float(np.linalg.norm(d)) / scale,
            written_rel=written,
        )
        check_record(mode, row)
        return out, row


def proposal(x, corrector):
    """Shared FP32 proposal and gate scores; no write to policy state."""
    import torch

    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        require(x.ndim == 3 and x.shape[0] == 1 and x.numel() > 0, "expected [1,N,D]")
        g = corrector(x.clone())
        require(
            torch.is_tensor(g)
            and g.shape == x.shape
            and g.is_floating_point()
            and g.device == x.device,
            "candidate mismatch",
        )
        d = g.float() - x
        token = (d.square().sum(-1) / x.square().sum(-1).clamp_min(1e-12)).sqrt().mean().item()
        pooled = (
            d.mean(1).square().sum(-1).sqrt() / x.mean(1).square().sum(-1).clamp_min(1e-12).sqrt()
        ).item()
        require(finite(token) and finite(pooled), "nonfinite scores")
        return d, token, pooled


@contextmanager
def projector_bridge(projector, mode, corrector, capture):
    """Optional torch bridge. capture(output_before, output_after, record) consumes tensors now.
    No checkpoint loading and no simulator side effects. Batch size must equal one.
    """
    require(callable(corrector) if mode.enabled else corrector is None, "mode/load mismatch")
    require(
        not getattr(projector, "training", False) and not getattr(corrector, "training", False),
        "eval mode required",
    )
    import torch

    def hook(module, args, output):
        require(torch.is_tensor(output), "expected a single tensor from the visual projector")
        with torch.no_grad(), torch.autocast(device_type=output.device.type, enabled=False):
            require(
                output.ndim == 3
                and output.shape[0] == 1
                and output.numel() > 0
                and output.is_floating_point()
                and bool(output.isfinite().all()),
                "invalid projector output",
            )
            if not mode.enabled:
                capture(output, output, off_record())
                return None
            x = output.float()
            d, token, pooled = proposal(x, corrector)
            decision = mode.decision(token, pooled)
            out = (x + d).to(output.dtype) if decision == "apply" else output
            scale = x.norm().clamp_min(1e-6)
            row = dict(
                decision=decision,
                token=token,
                pooled=pooled,
                candidate_rel=float((d.norm() / scale).item()),
                written_rel=float(((out.float() - x).norm() / scale).item())
                if decision == "apply"
                else 0.0,
            )
            check_record(mode, row)
            capture(output, out, row)
            return out if decision == "apply" else None

    require(not projector._forward_hooks, "projector already has a forward hook")
    handle = projector.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
