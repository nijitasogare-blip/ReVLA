# Running ReVLA in LIBERO

[Home](../README.md) · [Asset template](../configs/libero.example.json) · [Offline results](../paper/README.md)

Use the same local policy and initial states to compare **off**, **always**, **token** and **pooled**. One invocation runs one suite. The control loop is tested against synthetic interfaces on CPU; a real 7B rollout has **not** been verified for this packaged entry point. This is not a reproduction of the historical Bera pixel branch, an attack training pipeline or a physical robot controller.

## 1. Inspect the budget first

After installing ReVLA, run this from the repository root. `--plan` needs no weights, simulator, GPU or network. It validates the requested panel, not the local assets.

```bash
python -m revla.evaluate --suite libero_object --tasks 0 1 --trials 0 1 \
  --cal-trials 10 11 --scenes clean 255 200 --modes off always token pooled --plan
```

This is **4 clean calibration episodes + 48 evaluation episodes**. Task and trial IDs start at zero. The 10 settling steps are additional to the policy budget. A final action chunk can be cut short.

| `--suite` | Max policy steps | Max queries | Clean OFT reference (not ReVLA weights) |
|---|---:|---:|---|
| `libero_spatial` | 220 | 28 | [Spatial](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial) |
| `libero_object` | 280 | 35 | [Object](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-object) |
| `libero_goal` | 300 | 38 | [Goal](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-goal) |
| `libero_10` | 520 | 65 | [Long horizon](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-10) |

## 2. Simulation environment

Use a separate Linux environment with Python 3.10, BF16-capable CUDA, a matching PyTorch/torchvision pair (PyTorch ≥2.6), NumPy 1.26 for TensorFlow 2.15, and working MuJoCo offscreen rendering. For `--nf4`, install compatible `accelerate` and `bitsandbytes` builds. A CPU-only install can run the demo, tests, analysis and plans but not this backend.

Use reviewed local checkouts of [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Set up the upstream robot dependencies, including OFT's [Transformers fork](https://github.com/moojink/transformers-openvla-oft) for parallel decoding, `prismatic`, TensorFlow, and the LIBERO requirements in `experiments/robot/libero/libero_requirements.txt`. Configure LIBERO's BDDL, assets and initial-state paths before starting a run. Use only trusted upstream assets. For older NumPy initial states, ReVLA scopes NumPy array compatibility to the initial-state read, not the model loader.

**Version caveat:** the original OFT package pins PyTorch 2.2.0. Do not install that pin over ReVLA's environment. Use the OFT source tree on `PYTHONPATH` with a compatible dependency set rather than installing its conflicting PyTorch pins. The reference here is an interface target, not a locked CUDA environment. Record the exact checkout commits and dependencies used in each experiment. Example checks after provisioning:

```bash
export PYTHONPATH="$OFT_ROOT:$LIBERO_ROOT:${PYTHONPATH:-}"
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pip install -e .
python -m pip check
python -c 'import torch; from experiments.robot.libero import run_libero_eval; from libero.libero import benchmark; print(torch.__version__, torch.cuda.is_available(), list(benchmark.get_benchmark_dict()))'
```

### Check the real simulator without a policy

On Linux with OSMesa installed, run the following in a fresh process. It reads every task's initial states and renders **only task 0, trial 0** of each suite after ten settling steps. Both processed camera arrays must change between the three conditions. No policy inference or task success is measured.

```bash
CUDA_VISIBLE_DEVICES=-1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python -m examples.check_libero
```

The local smoke environment used Python 3.10, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 1.26.4, TensorFlow 2.15.0, the OFT Transformers fork reporting 4.40.1, robosuite 1.4.1 and MuJoCo 2.3.7. It also contained accelerate 1.15.0, PEFT 0.12.0 and bitsandbytes 0.49.2. These are observed versions, **not** a verified 7B GPU dependency lock.

## Local assets

Copy the [example JSON](../configs/libero.example.json) to `configs/libero.local.json` and edit the entry for your suite. Relative paths resolve against the **JSON directory**. The paths are examples, not prescribed filenames. Use a separate output folder outside the model tree.

| Key | Required contents |
|---|---|
| `base` | Local OFT 7B directory, config, tokenizer, image processor and SafeTensors shards. The loader uses the installed OFT classes rather than synchronizing checkpoint Python files. |
| `adapter` | Optional local PEFT adapter directory with config and SafeTensors. Omit when not used. |
| `action_head`, `proprio` | Explicit files from the matching run: L1 head and 8-D proprio projector. Raw state dicts, not optimizer bundles. SafeTensors or trusted weights-only PyTorch files. |
| `statistics`, `unnorm_key` | Dataset statistics JSON containing `action` and `proprio` under the suite name or its `_no_noops` key. |
| `corrector` | Suite-specific 4096 → 512 → 4096 residual MLP. Not needed for `--modes off`. |

Do not swap heads or normalization statistics between checkpoints just because their shapes agree. Checkpoint hashing reads each non-hidden file in the base and adapter directories, so the first startup and resume may take time. A clean base and synthetic demo model cannot reproduce published recovery rates.

## 3. Run a clean smoke test

Start with two unmodified clean episodes using a known-good checkpoint. If both fail, check the heads, normalization key, dataset paths and preprocessing before scaling up. BF16 is the default; append `--nf4` consistently for four-bit inference.

```bash
python -m revla.evaluate --suite libero_object --config configs/libero.local.json \
  --out runs/object-smoke --tasks 0 --trials 0 1 --scenes clean --modes off
```

## 4. Compare corrections

```bash
python -m revla.evaluate --suite libero_object --config configs/libero.local.json \
  --out runs/object-panel --tasks 0 1 --trials 0 1 --cal-trials 10 11 \
  --scenes clean 255 200 --modes off always token pooled
```

Use a new output directory for each suite and repeat. This small panel exercises the interface; it is not enough for a performance claim. For ten tasks use `--tasks 0 1 2 3 4 5 6 7 8 9`. Choose evaluation and calibration indices independently of any training set. The runner rejects repeated indices and duplicate state vectors within a task, but cannot infer training exposure.

- For gated modes only, specify `--cal-trials`. Both scores are measured on the unmodified clean policy at every query, including failed episodes. No proposed edit is written during calibration. Freeze the task/episode-balanced p95 before evaluation; ties are accepted.
- `clean` passes through the camera frames. `255` and `200` select fixed simulation conditions: a centered 26 × 26 grayscale square in both 256 × 256 RGB views before resizing. The simulator's original arrays remain unchanged. These are distinct from older 224-pixel preprocessing variants.
- Environment seed 0, policy seed 7, two views, center crop, proprioception, 8 × 7 continuous actions per query. An invalid step count, ambiguous binary gripper command or reset mismatch fails the run. Errors do not become failed trials.

## 5. Inspect and resume

`manifest.json` records the panel, asset digests, initial-state fingerprints and task instructions. Each completed episode has a separate checksummed JSON record with the applied and skipped counts and executed action prefixes. `calibration.json` stores threshold summaries for gated runs. `summary.json` is written after the panel completes. For a clean comparison with `off`, retention divides retained successes by **baseline successes**, not all trials; it is `null` if that denominator is zero. Cue-present success is absolute recovery, not a fraction of failures converted.

To continue an interrupted run, repeat the exact invocation with `--resume` and the same upstream software. The runner checks the manifest and validates completed records before reuse. It does not fingerprint every installed library or simulator asset. A stale `running.lock` after a process crash requires operator review: confirm the recorded process is no longer writing before clearing it. Never share an output directory between concurrent jobs. Use an empty new destination to start over.
