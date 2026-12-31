<h1 align="center">ReVLA</h1>

<p align="center"><strong>Representation-Level Recovery for Backdoored Vision-Language-Action Policies</strong></p>

<p align="center">
  <a href="#run-locally"><img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-316C9B"></a>
  <a href="revla/model.py"><img alt="PyTorch 2.6 or newer" src="https://img.shields.io/badge/PyTorch-2.6%2B-B55318"></a>
  <a href="docs/evaluation.md"><img alt="Four LIBERO suites" src="https://img.shields.io/badge/LIBERO-4%20suites-00766D"></a>
  <a href="paper/README.md"><img alt="Offline analysis" src="https://img.shields.io/badge/Analysis-offline-394B65"></a>
</p>

<p align="center">
  <a href="#run-locally">Quick start</a> · <a href="#what-the-data-show">Results</a> · <a href="docs/evaluation.md">Simulation guide</a> · <a href="#train-a-corrector">Training</a> · <a href="#checkpoints">Checkpoints</a>
</p>

ReVLA edits the visual tokens that enter a frozen robot policy. A small residual MLP proposes a change to each token. A gate then accepts the entire proposal or passes the original tokens through. **The policy still acts when the gate skips.**

![Offline residual training and clean calibration, followed by selective correction at the frozen policy's visual projector](assets/overview.png)

**Choose a starting point:** run a [tiny CPU example](examples/demo.py), [recalculate paper statistics](paper/README.md), or [evaluate your own local OFT checkpoint](docs/evaluation.md). Only the last option needs a simulator and a GPU.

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

![Representation repair leads in seven of eight comparisons. Pixel repair leads by 15 percentage points on Spatial at level 255.](assets/recovery.png)

<details>
<summary>Exact success counts and chart source</summary>

| LIBERO suite | Level 255 · X → R | Level 200 · X → R |
|---|---:|---:|
| Spatial | **85** → 70 | 57 → **71** |
| Object | 50 → **90** | 16 → **87** |
| Goal | 65 → **72** | 15 → **74** |
| LIBERO-10 | 5 → **67** | 6 → **68** |

Rebuild the chart from [task counts](paper/recovery.csv) with `python -m paper.plot_recovery` (install `matplotlib>=3.7` first).

</details>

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

## Simulation

Plan a run without downloading assets or starting a simulator:

```bash
python -m revla.evaluate --suite libero_object --plan
```

The [simulation guide](docs/evaluation.md) covers Spatial, Object, Goal and LIBERO-10, including local checkpoint layout, clean calibration, paired evaluation, resume checks and output interpretation. A [policy-free smoke test](examples/check_libero.py) checks real LIBERO rendering on CPU. The full policy loop is tested with simulated model interfaces, not a new 7B benchmark run.

## Checkpoints

**No ReVLA weights have been published yet.** Use your own [trained corrector](#train-a-corrector). A clean [OpenVLA-OFT checkpoint](docs/evaluation.md#local-assets) alone is useful for an integration check, not for reproducing the backdoored-policy comparison. Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) separately and respect upstream terms.
