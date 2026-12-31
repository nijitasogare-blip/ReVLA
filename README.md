# ReVLA

**ReVLA: Representation-Level Recovery for Backdoored Vision-Language-Action Policies**

ReVLA edits the visual tokens that enter a frozen robot policy. A small residual MLP proposes a change to each token. A gate then accepts the entire proposal or passes the original tokens through. **The policy still acts when the gate skips.**

This repository contains the defense implementation, a CPU example, a clean LIBERO-Object adapter, and scripts to recalculate selected paper results. It does not bundle policy weights, trained correctors, camera observations, or a simulator. The earlier working title was *Recovering Manipulation Tasks by Correcting Visual Tokens in Backdoored VLA Policies*.

## Run locally

Use Python 3.10+ in a fresh virtual environment. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) appropriate for your platform. From the repository root:

```bash
python -m pip install -e .
python -m examples.demo
python -m paper.report
python -m unittest discover -s tests -v
```

The demo trains a tiny model on synthetic pairs, reloads its SafeTensors checkpoint, calibrates on separate observations, and prints a decision for one query. No GPU, external accounts or pretrained assets are required after installation. The demo's output is **not** a benchmark result.

## What the data show

Recovery means **task success with the cue present**. Each cell is successes out of 100 trials *per method* in simulation. X is a local Bera-style pixel repair; R is the historical representation branch.

| LIBERO suite | Level 255 · X → R | Level 200 · X → R |
|---|---:|---:|
| Spatial | **85** → 70 | 57 → **71** |
| Object | 50 → **90** | 16 → **87** |
| Goal | 65 → **72** | 15 → **74** |
| LIBERO-10 | 5 → **67** | 6 → **68** |

R has higher point estimates in seven of eight comparisons. Pixel repair leads on Spatial at 255. The training priors differ, initial-state matching is nominal, and the historical representation branch recorded no skips. This table does **not** establish a benefit from gating. See [what the offline analysis reproduces](paper/README.md) for the separate feature and clean development studies.

## Train a corrector

Supply a directory with three aligned arrays, one row per paired observation. Both views of a pair must represent **the same state** and use the same projector and token order.

| Input | Shape | Contents |
|---|---|---|
| `z_clean.npy` | `[M, N, D]` | Clean projected tokens, floating point |
| `z_trig.npy` | `[M, N, D]` | Corresponding corrupted tokens, floating point |
| `meta.npz` | `task: [M]` | Nonnegative integer task IDs |

```bash
python -m revla.train data/object outputs/object.safetensors --holdout 8 9 --steps 2000 --batch 16 --device cpu
```

Training memory-maps features, excludes the requested tasks, and minimizes reconstruction MSE plus a clean identity loss (`--identity-weight 1.0`). The default hidden width is 512. This implements the unweighted objective, not every experimental variant. The Object configuration uses 512 tokens of width 4096 and a shared 4096 → 512 → 4096 MLP with GELU. Keep the corrector in float32. Do not reuse thresholds across policies or suites.

## Intervene at the projector

The hook expects a single tensor `[1, N, D]` **before** proprioception is appended. Given an eval-mode `policy`, a matching corrector on the projector output device, and a separately calibrated `threshold`:

```python
from revla import Mode, projector_bridge

records = []
with projector_bridge(policy.projector, Mode("pooled", threshold), corrector,
                      lambda before, after, row: records.append(row)):
    action = policy.predict_action(**inputs)
```

`load_corrector(path, device=...)` accepts a SafeTensors state dict or a trusted legacy MLP checkpoint (`.pt`, weights-only). The residual map already includes its input. Never add the original tokens a second time. Use the hook in a single inference stream, without other forward hooks. Treat the callback tensors as read-only.

| Mode | Decision |
|---|---|
| `off` | No corrector; pass `None` |
| `always` | Write every proposal |
| `token` | Threshold the mean of per-token relative edit norms |
| `pooled` | Threshold the norm of the mean edit divided by the norm of the mean input |

Both gates use `score >= threshold` and a denominator floor of `1e-6`. A skip avoids writing but not computing the proposal. For calibration, replay all queries from **unmodified** clean trajectories including failures, discard proposed outputs, and call `weighted95(episode_scores, tasks=task_ids)` separately for each score. Freeze thresholds before evaluation.

## Integration and scope

[`revla/oft.py`](revla/oft.py) takes caller-supplied [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) components. [`tests/test_oft.py`](tests/test_oft.py) shows the complete injection interface with a fake environment. The clean Object adapter seeds the environment before reset, checks initial-state and model identifiers, waits 10 steps, and executes up to 280 policy steps in chunks of eight. It rejects incomplete episodes and ambiguous binary gripper commands rather than counting errors as failures.

The offline tests do not start a robot or establish real-world safety. The adapter is not an end-to-end launcher for the historical four-suite comparison. Obtain upstream software and assets separately under their respective terms.
