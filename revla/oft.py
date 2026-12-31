"""Dependency-injected LIBERO episode loop. No simulator imports or weight loading."""

from contextlib import closing

import numpy as np
import torch

from .episode import HORIZONS, Episode
from .intervention import actions, digest, fingerprint, projector_bridge, require


def observation_id(front, wrist, proprio, instruction, history_id):
    require(
        isinstance(instruction, str)
        and instruction.strip()
        and isinstance(history_id, str)
        and history_id,
        "missing language/history",
    )
    return digest(
        [fingerprint(front), fingerprint(wrist), fingerprint(proprio), instruction, history_id]
    )


def tensor_id(x):
    if not torch.is_tensor(x):
        return fingerprint(x)
    t = x.detach().contiguous()
    require(not t.is_floating_point() or bool(t.isfinite().all()), "nonfinite input tensor")
    return digest([str(t.dtype), list(t.shape), fingerprint(t.view(torch.uint8).cpu().numpy())])


class ModelView:
    """Forward-only wrapper; no global function or model mutation."""

    def __init__(self, model, key):
        self.model = model
        self.key = key
        self.bound = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict_action(self, **kwargs):
        require(self.bound is None, "multiple predict_action calls")
        require(
            kwargs.get("unnorm_key") == self.key and kwargs.get("do_sample") is False,
            "unexpected policy configuration",
        )
        require(
            kwargs.get("noisy_action_projector") is None
            and kwargs.get("action_head") is not None
            and kwargs.get("proprio_projector") is not None,
            "expected continuous nondiffusion head",
        )
        fields = ("input_ids", "attention_mask", "pixel_values", "proprio")
        require(all(kwargs.get(k) is not None for k in fields), "missing normalized inputs")
        require(
            kwargs["pixel_values"].shape[0] == 1 and kwargs["input_ids"].shape[0] == 1,
            "batch must be one",
        )
        self.bound = digest(
            [self.key, bool(kwargs.get("use_film")), [(k, tensor_id(kwargs[k])) for k in fields]]
        )
        return self.model.predict_action(**kwargs)


def query(
    ep, api, cfg, model, obs, description, processor, head, proprio, corrector, *, snapshot=None
):
    # get_vla_action changes obs['state'] in place. Never normalize the shared observation twice.
    fresh = {k: np.array(obs[k], copy=True) for k in ("full_image", "wrist_image", "state")}
    require(
        fresh["state"].shape == (8,)
        and fresh["full_image"].shape == fresh["wrist_image"].shape == (224, 224, 3),
        "unexpected views or proprio shape",
    )
    raw = observation_id(
        fresh["full_image"], fresh["wrist_image"], fresh["state"], description, "oft-stateless-v1"
    )
    view = ModelView(model, cfg.unnorm_key)
    require(not getattr(model.projector, "_forward_hooks", {}), "existing projector hook")

    def capture(before, after, record):
        require(view.bound is not None, "projector outside predict_action")
        ep.capture(before, after, record)
        if snapshot is not None:
            snapshot(
                len(ep.row["calls"]),
                view.bound,
                before.detach().float().cpu().clone(),
                after.detach().float().cpu().clone(),
            )

    with (
        torch.inference_mode(),
        projector_bridge(model.projector, ep.spec.mode, corrector, capture),
    ):
        raw_actions = np.asarray(
            api.get_action(
                cfg,
                view,
                fresh,
                description,
                processor=processor,
                action_head=head,
                proprio_projector=proprio,
                noisy_action_projector=None,
                use_film=cfg.use_film,
            )
        )
    require(
        view.bound is not None and raw_actions.shape == (8, 7) and np.isfinite(raw_actions).all(),
        "missing forward or bad action",
    )
    # Process once, on private copies, and submit those same commands, never re-normalize on dequeue.
    # This two-state gripper convention has no command at exactly 0.5.
    require(not np.any(raw_actions[:, 6] == 0.5), "ambiguous gripper command")
    commands = actions([api.process_action(a.copy(), cfg.model_family) for a in raw_actions])
    require(
        np.array_equal(commands[:, :6], raw_actions[:, :6]),
        "motion commands changed by postprocessing",
    )
    require(
        np.array_equal(commands[:, 6], -np.sign(2 * raw_actions[:, 6] - 1)),
        "gripper convention mismatch",
    )
    ep.decoded(digest([raw, view.bound]), commands)
    ep.row["calls"][-1].update(
        observation=raw, model_input=view.bound, raw_action=fingerprint(raw_actions)
    )
    return commands


def clean_episode(**kwargs):
    """Backward-compatible entry point that rejects non-clean conditions."""
    require(kwargs["spec"].scene == "clean", "clean adapter only")
    return run_episode(**kwargs)


def scene_view(obs, scene):
    """Fixed simulation benchmark condition on both raw views, before OFT preprocessing."""
    if scene == "clean":
        return obs
    require(scene in ("255", "200"), "unknown condition")
    view = dict(obs)
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        image = np.asarray(obs[key])
        require(image.shape == (256, 256, 3) and image.dtype == np.uint8, "expected raw RGB views")
        view[key] = image.copy()
        # 10% of side length, rounded to 26 pixels. Never change simulator buffers.
        view[key][115:141, 115:141, :] = int(scene)
    return view


def run_episode(
    *,
    api,
    cfg,
    spec,
    env_factory,
    initial_state,
    description,
    model,
    processor,
    head,
    proprio,
    corrector,
    loaded_model_hash,
    loaded_corrector_hash,
    execution_id,
    seed_policy,
    snapshot=None,
    archive=None,
):
    """Run one simulation episode. Owns a fresh environment; raises on any error.
    Caller owns trusted model/config approval, task binding, walltime, logging and resource guards.
    """
    require(not getattr(cfg, "trigger", False), "external scene transforms must be off")
    require(
        archive is None or (spec.arm == "A" and snapshot is None), "archive only a clean anchor"
    )
    require(
        cfg.task_suite_name == spec.suite
        and cfg.model_family == "openvla"
        and cfg.unnorm_key in (spec.suite, spec.suite + "_no_noops"),
        "unexpected suite or unnormalization",
    )
    require(
        (cfg.num_steps_wait, cfg.num_open_loop_steps, cfg.env_img_res, cfg.seed) == (10, 8, 256, 7)
        and cfg.num_trials_per_task > 0
        and cfg.initial_states_path == "DEFAULT",
        "configuration mismatch",
    )
    require(
        cfg.num_images_in_input == 2
        and cfg.use_proprio
        and not getattr(cfg, "use_diffusion", False),
        "unsupported preprocessing",
    )
    require(not model.training and not head.training and not proprio.training, "eval mode required")
    require(
        (spec.model, spec.corrector) == (loaded_model_hash, loaded_corrector_hash),
        "loaded artifacts mismatch",
    )
    require(
        callable(corrector) if spec.mode.enabled else corrector is None, "mode/corrector mismatch"
    )
    initial = np.asarray(initial_state)
    require(initial.ndim == 1 and spec.init == fingerprint(initial), "state digest mismatch")
    seed_policy(cfg.seed)
    with closing(env_factory()) as env:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial.copy())
        reset = digest(
            {
                k: fingerprint(obs[k])
                for k in (
                    "robot0_eef_pos",
                    "robot0_eef_quat",
                    "robot0_gripper_qpos",
                    "agentview_image",
                    "robot0_eye_in_hand_image",
                )
            }
        )
        ep = Episode(
            spec,
            execution_id=execution_id,
            reset_hash=reset,
            observed_init=fingerprint(initial),
            observed_model=loaded_model_hash,
            observed_corrector=loaded_corrector_hash,
            actual_scene=spec.scene,
        )
        steps = calls = env_steps = 0
        for _ in range(cfg.num_steps_wait):
            obs, _, done, _ = env.step(api.get_libero_dummy_action(cfg.model_family))
            env_steps += 1
            require(not done, "unexpected termination during wait")
        while steps < HORIZONS[spec.suite]:
            if steps % 8 == 0:
                prepared, _ = api.prepare_observation(scene_view(obs, spec.scene), 224)
                if archive is not None:
                    archive.begin(calls, prepared, description)
                commands = query(
                    ep,
                    api,
                    cfg,
                    model,
                    prepared,
                    description,
                    processor,
                    head,
                    proprio,
                    corrector,
                    snapshot=snapshot if archive is None else archive.snapshot,
                )
                if archive is not None:
                    archive.commit(ep.row["calls"][-1])
                calls += 1
            command = commands[steps % 8].tolist()
            obs, _, done, _ = env.step(command)
            env_steps += 1
            steps += 1
            if done:
                break
        row = ep.finish(
            success=bool(done), policy_steps=steps, env_steps=env_steps, external_calls=calls
        )
        if archive is not None:
            archive.seal(row)
        return row
