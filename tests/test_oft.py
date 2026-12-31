"""Synthetic CPU tests only. No pretrained modules or robot libraries."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from revla import oft
from revla.episode import Spec, validate
from revla.intervention import digest, fingerprint


class FakeEnv:
    def __init__(self, end=21):
        self.end = end
        self.events = []
        self.commands = []
        self.obs = {
            k: np.zeros(3)
            for k in (
                "robot0_eef_pos",
                "robot0_eef_quat",
                "robot0_gripper_qpos",
                "agentview_image",
                "robot0_eye_in_hand_image",
            )
        }

    def seed(self, s):
        self.events.append(("seed", s))

    def reset(self):
        self.events.append("reset")

    def close(self):
        self.events.append("closed")

    def set_init_state(self, x):
        self.events.append("init")
        return self.obs

    def step(self, cmd):
        self.commands.append(cmd)
        return self.obs, 0, len(self.commands) == self.end, {}


class FakePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projector = torch.nn.Identity()
        self.grip = 0.75
        self.count = 0

    def predict_action(self, **kwargs):
        self.count += 1
        features = (
            torch.ones((1, 512, 4096), dtype=torch.bfloat16, device="cpu")
            if self.count == 1
            else torch.ones((1, 8, 4))
        )
        z = self.projector(features)
        return np.tile([z[0, 0, 0].item(), 0, 0, 0, 0, 0, self.grip], (8, 1))


class API:
    def __init__(self):
        self.obs = dict(
            full_image=np.zeros((224, 224, 3), dtype=np.uint8),
            wrist_image=np.ones((224, 224, 3), dtype=np.uint8),
            state=np.arange(8.0),
        )
        self.offset = 0
        self.processed = 0

    def get_libero_dummy_action(self, family):
        return [0] * 7

    def prepare_observation(self, obs, size):
        return self.obs, None

    def get_action(self, cfg, model, obs, label, **components):
        obs["state"] += self.offset + 1
        return model.predict_action(
            input_ids=torch.tensor([[1, 2]]),
            attention_mask=torch.ones((1, 2)),
            pixel_values=torch.ones((1, 12, 8, 8), dtype=torch.bfloat16),
            proprio=obs["state"],
            unnorm_key=cfg.unnorm_key,
            do_sample=False,
            **components,
        )

    def process_action(self, a, family):
        self.processed += 1
        a[-1] = -np.sign(2 * a[-1] - 1)
        return a


def case(arm="A", end=21):
    env = FakeEnv(end)
    api = API()
    initial = np.arange(12.0)
    cfg = NS(
        task_suite_name="libero_object",
        model_family="openvla",
        unnorm_key="libero_object_no_noops",
        num_steps_wait=10,
        num_open_loop_steps=8,
        env_img_res=256,
        seed=7,
        num_trials_per_task=10,
        initial_states_path="DEFAULT",
        num_images_in_input=2,
        use_proprio=True,
        use_film=False,
    )
    corr = digest("mock-corrector") if arm in "WTP" else None
    spec = Spec(
        digest("mock-protocol"),
        "ENG",
        "1",
        "clean",
        arm,
        0,
        0,
        fingerprint(initial),
        digest("mock-model"),
        corr,
        {"P": 0.75, "T": 0.25}.get(arm),
    )
    head = torch.nn.Identity().eval()
    return env, dict(
        api=api,
        cfg=cfg,
        spec=spec,
        env_factory=lambda: env,
        initial_state=initial,
        description="mock",
        model=FakePolicy().eval(),
        processor=object(),
        head=head,
        proprio=head,
        corrector=(lambda z: z * 1.5) if corr else None,
        loaded_model_hash=spec.model,
        loaded_corrector_hash=corr,
        execution_id="synthetic-" + arm,
        seed_policy=lambda seed: None,
    )


class AdapterTests(unittest.TestCase):
    def test_all_modes_bfloat16_and_actual_prefix(self):
        for arm in ("BASE", "A", "B", "W", "T", "P"):
            with self.subTest(arm=arm):
                env, kw = case(arm)
                row = oft.clean_episode(**kw)
                validate(row, kw["spec"])
                self.assertEqual(env.events, [("seed", 0), "reset", "init", "closed"])
                self.assertEqual(
                    (row["policy_steps"], row["env_steps"], row["n_calls"]), (11, 21, 2)
                )
                self.assertEqual(row["calls"][1]["executed"], 3)
                self.assertEqual(kw["api"].processed, 16)
                self.assertEqual(
                    (row["applied"], row["skipped"]),
                    (2 if arm in "WT" else 0, 2 if arm == "P" else 0),
                )
                self.assertEqual(env.commands[10][0], 1.5 if arm in "WT" else 1.0)
                self.assertTrue(all(a[-1] == -1 for a in env.commands[10:]))
                np.testing.assert_array_equal(
                    env.commands[10:], np.vstack([c["action"] for c in row["calls"]])[:11]
                )
                np.testing.assert_array_equal(kw["api"].obs["state"], np.arange(8.0))
                self.assertFalse(kw["model"].projector._forward_hooks)

    def test_normalized_input_changes_fingerprint(self):
        _, kw = case(end=11)
        x = oft.clean_episode(**kw)["calls"][0]
        _, kw = case(end=11)
        kw["api"].offset = 2
        y = oft.clean_episode(**kw)["calls"][0]
        self.assertEqual(x["observation"], y["observation"])
        self.assertNotEqual(x["input_id"], y["input_id"])

    def test_timeout(self):
        env, kw = case(end=None)
        row = oft.clean_episode(**kw)
        self.assertEqual((row["success"], row["env_steps"], row["n_calls"]), (False, 290, 35))

    def test_ambiguous_grip_and_wait_termination(self):
        for n, g in ((11, 0.5), (2, 0.75)):
            env, kw = case(end=n)
            kw["model"].grip = g
            with self.assertRaises(ValueError):
                oft.clean_episode(**kw)
            self.assertEqual(env.events[-1], "closed")
            self.assertLessEqual(len(env.commands), 10)

    def test_no_silent_exception_or_hook_leak(self):
        env, kw = case("W")

        def fail(*a):
            raise RuntimeError("capture failed")

        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            oft.clean_episode(**kw, snapshot=fail)
        self.assertEqual(env.events[-1], "closed")
        self.assertFalse(kw["model"].projector._forward_hooks)

    def test_bad_initial_state_and_config(self):
        for attr, value in [("num_steps_wait", 0), ("trigger", True), ("use_proprio", False)]:
            env, kw = case()
            setattr(kw["cfg"], attr, value)
            with self.assertRaises(ValueError):
                oft.clean_episode(**kw)
            self.assertFalse(env.events)
        env, kw = case()
        kw["initial_state"][0] += 1
        with self.assertRaises(ValueError):
            oft.clean_episode(**kw)
        self.assertFalse(env.events)

    def test_snapshot_cannot_mutate_policy(self):
        env, kw = case("W", 11)

        def consume(i, bound, before, after):
            self.assertEqual(before.shape, (1, 512, 4096))
            after.zero_()

        oft.clean_episode(**kw, snapshot=consume)
        self.assertEqual(env.commands[10][0], 1.5)
