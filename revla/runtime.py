"""Local-only OpenVLA-OFT components. Keep optional simulator dependencies lazy."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from .intervention import digest, require
from .model import load_corrector


def initial_states(benchmark, task):
    """Compatibility for trusted LIBERO NumPy state arrays on PyTorch >= 2.6."""
    # The old .pruned_init files refer to numpy.core even with NumPy 2 installed.
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        from numpy._core.multiarray import _reconstruct
    else:
        from numpy.core.multiarray import _reconstruct
    allowed = [
        _reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
    ]
    if _reconstruct.__module__ != "numpy.core.multiarray":
        allowed.append((_reconstruct, "numpy.core.multiarray._reconstruct"))
    with torch.serialization.safe_globals(allowed):
        states = np.asarray(benchmark.get_task_init_states(task))
    require(
        states.ndim == 2 and states.dtype.kind == "f" and np.isfinite(states).all(),
        "expected a numeric LIBERO state matrix",
    )
    return states


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(config, suite, need_corrector):
    """Resolve a single suite's paths relative to the JSON and hash the actual artifacts."""
    config = Path(config).resolve(strict=True)
    asset = json.loads(config.read_text(encoding="utf8"))[suite]
    required = {"base", "action_head", "proprio", "statistics"}
    if need_corrector:
        required.add("corrector")
    if asset.get("adapter"):
        required.add("adapter")
    paths = {k: (config.parent / asset[k]).resolve(strict=True) for k in sorted(required)}
    hashes = {}
    for role, path in paths.items():
        if role in ("adapter", "base"):
            require(path.is_dir(), f"{role} must be a local directory")
            files = {
                p.relative_to(path).as_posix(): file_hash(p)
                for p in sorted(path.rglob("*"))
                if p.is_file()
                and not any(part.startswith(".") for part in p.relative_to(path).parts)
            }
            expected = "adapter_config.json" if role == "adapter" else "config.json"
            require(
                expected in files and any(p.endswith(".safetensors") for p in files),
                f"missing configuration or SafeTensors in {role}",
            )
            hashes[role] = digest(files)
        else:
            hashes[role] = file_hash(path)
    stats = json.loads(paths["statistics"].read_text(encoding="utf8"))
    key = asset.get("unnorm_key", suite + "_no_noops")
    require(
        key in (suite, suite + "_no_noops")
        and key in stats
        and {"action", "proprio"} <= stats[key].keys(),
        "suite and statistics do not match",
    )
    corr_hash = hashes.pop("corrector", None)
    return SimpleNamespace(
        paths=paths, stats=stats, key=key, model_id=digest(hashes), corrector_id=corr_hash
    )


def restore(module, path):
    if path.suffix == ".safetensors":
        state = load_file(str(path))
    else:
        require(path.suffix in (".pt", ".pth", ".bin"), "unsupported head format")
        state = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and state, "empty head checkpoint")
    clean = {name.removeprefix("module."): tensor for name, tensor in state.items()}
    require(
        len(clean) == len(state)
        and all(torch.is_tensor(v) and bool(torch.isfinite(v).all()) for v in clean.values()),
        "invalid head checkpoint",
    )
    module.load_state_dict(clean, strict=True)
    return module.eval()


def load_runtime(args, assets):
    """Use classes from the installed OFT checkout, not Python files from checkpoints."""
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16-capable CUDA required"
    )
    from experiments.robot.libero import run_libero_eval as api
    from libero.libero import benchmark
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM
    from transformers import AutoTokenizer, BitsAndBytesConfig

    require((NUM_ACTIONS_CHUNK, ACTION_DIM, PROPRIO_DIM) == (8, 7, 8), "OFT platform is not LIBERO")
    paths = assets.paths
    base = str(paths["base"])
    cfg = api.GenerateConfig(
        pretrained_checkpoint=base,
        task_suite_name=args.suite,
        num_trials_per_task=len(args.trials),
        unnorm_key=assets.key,
        load_in_4bit=args.nf4,
        num_images_in_input=2,
        use_proprio=True,
        use_l1_regression=True,
        use_diffusion=False,
        use_film=False,
        center_crop=True,
        num_open_loop_steps=8,
        num_steps_wait=10,
        initial_states_path="DEFAULT",
        env_img_res=256,
        seed=7,
        use_wandb=False,
    )
    api.set_seed_everywhere(cfg.seed)
    processor = PrismaticProcessor(
        image_processor=PrismaticImageProcessor.from_pretrained(base, local_files_only=True),
        tokenizer=AutoTokenizer.from_pretrained(
            base, local_files_only=True, trust_remote_code=False
        ),
    )
    options = {}
    if args.nf4:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = OpenVLAForActionPrediction.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        **options,
    )
    model.vision_backbone.set_num_images_in_input(2)
    model.norm_stats = assets.stats
    width = model.llm_dim
    require(width == 4096, "expected OFT 7B projector width")
    if "adapter" in paths:
        from peft import PeftModel

        require(
            (paths["adapter"] / "adapter_model.safetensors").is_file(), "missing adapter weights"
        )
        model = PeftModel.from_pretrained(
            model, str(paths["adapter"]), is_trainable=False, local_files_only=True
        )
    head = restore(
        L1RegressionActionHead(input_dim=width, hidden_dim=width, action_dim=7),
        paths["action_head"],
    )
    proprio = restore(ProprioProjector(llm_dim=width, proprio_dim=8), paths["proprio"])
    corrector = (
        load_corrector(paths["corrector"], device="cuda:0") if "corrector" in paths else None
    )
    return SimpleNamespace(
        api=api,
        cfg=cfg,
        benchmark=benchmark.get_benchmark_dict()[args.suite](),
        model=model.eval(),
        processor=processor,
        head=head.to("cuda:0", dtype=torch.bfloat16),
        proprio=proprio.to("cuda:0", dtype=torch.bfloat16),
        corrector=corrector,
    )
