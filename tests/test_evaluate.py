"""Run the full orchestration on tiny policy tensors; no simulator or weights required."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from test_oft import API, FakeEnv, FakePolicy, case

from revla import evaluate
from revla.episode import HORIZONS, validate
from revla.intervention import digest
from revla.oft import run_episode, scene_view
from revla.runtime import initial_states, inventory, restore


class TinyPolicy(FakePolicy):
    def predict_action(self, **kwargs):
        z = self.projector(torch.ones(1, 3, 2))
        return np.tile([z[0, 0, 0].item(), 0, 0, 0, 0, 0, 0.75], (8, 1))


class SimAPI(API):
    def __init__(self):
        super().__init__()
        self.envs = []
        self.colors = []

    def get_libero_env(self, task, family, resolution):
        env = FakeEnv(11)
        self.envs.append(env)
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            env.obs[key] = np.zeros((resolution, resolution, 3), np.uint8)
        return env, task.language

    def set_seed_everywhere(self, seed):
        if seed != 7:
            raise AssertionError("policy seed changed")

    def prepare_observation(self, obs, size):
        self.colors.append(int(obs["agentview_image"][128, 128, 0]))
        return super().prepare_observation(obs, size)


def runtime(suite):
    _, kw = case()
    cfg = kw["cfg"]
    cfg.task_suite_name = suite
    cfg.unnorm_key = suite + "_no_noops"
    corrector = torch.nn.Linear(2, 2, bias=False).eval()
    with torch.no_grad():
        corrector.weight.copy_(torch.eye(2) * 1.5)
    bench = NS(
        get_task=lambda i: NS(language=f"task {i}"),
        get_task_init_states=lambda i: np.arange(8.0).reshape(4, 2),
    )
    return NS(
        api=SimAPI(),
        cfg=cfg,
        benchmark=bench,
        model=TinyPolicy().eval(),
        processor=object(),
        head=kw["head"],
        proprio=kw["proprio"],
        corrector=corrector,
    )


class Evaluation(unittest.TestCase):
    def test_trusted_numpy_state_reader(self):
        states = np.ones((50, 110), dtype=np.float64)
        buf = io.BytesIO()
        torch.save(states, buf)
        buf.seek(0)
        before = torch.serialization.get_safe_globals().copy()
        bench = NS(get_task_init_states=lambda task: torch.load(buf, weights_only=True))
        np.testing.assert_array_equal(initial_states(bench, 0), states)
        self.assertEqual(before, torch.serialization.get_safe_globals())

    def test_horizons_and_last_prefix(self):
        for suite, steps, calls in [
            ("libero_spatial", 220, 28),
            ("libero_object", 280, 35),
            ("libero_goal", 300, 38),
            ("libero_10", 520, 65),
        ]:
            with self.subTest(suite=suite):
                env, kw = case(end=None)
                kw["model"] = TinyPolicy().eval()
                kw["spec"] = replace(kw["spec"], suite=suite)
                kw["cfg"].task_suite_name = suite
                kw["cfg"].unnorm_key = suite
                row = run_episode(**kw)
                self.assertEqual(
                    (row["policy_steps"], row["n_calls"], row["env_steps"]),
                    (steps, calls, steps + 10),
                )
                self.assertEqual(row["calls"][-1]["executed"], steps % 8 or 8)
                self.assertFalse(row["success"])
                self.assertEqual(env.events[-1], "closed")
                row["policy_steps"] -= 1
                with self.assertRaises(ValueError):
                    validate(row, kw["spec"])

    def test_views(self):
        obs = {
            k: np.zeros((256, 256, 3), np.uint8)
            for k in ("agentview_image", "robot0_eye_in_hand_image")
        }
        for level in ("255", "200"):
            modified = scene_view(obs, level)
            for key in obs:
                self.assertEqual(np.sum(modified[key] == int(level)), 26 * 26 * 3)
                self.assertFalse(obs[key].any())
        with self.assertRaises(ValueError):
            scene_view({k: v[:224] for k, v in obs.items()}, "200")

    def test_panel_and_resume(self):
        for suite in HORIZONS:
            with (
                self.subTest(suite=suite),
                tempfile.TemporaryDirectory() as tmp,
                redirect_stdout(io.StringIO()),
            ):
                rt = runtime(suite)
                asset = NS(
                    model_id=digest("model"),
                    corrector_id=digest("corrector"),
                    key=rt.cfg.unnorm_key,
                )
                args = evaluate.parse(
                    [
                        "--suite",
                        suite,
                        "--config",
                        "example.json",
                        "--out",
                        str(Path(tmp) / "run"),
                        "--scenes",
                        "clean",
                        "255",
                        "200",
                        "--modes",
                        "off",
                        "always",
                        "token",
                        "pooled",
                        "--cal-trials",
                        "1",
                    ]
                )
                summary = evaluate.panel(args, rt, asset)
                self.assertEqual(summary["calibration"]["pooled"]["threshold"], 0.5)
                self.assertEqual(rt.api.colors, [0] * 5 + [255] * 4 + [200] * 4)
                self.assertEqual(
                    [env.commands[-1][0] for env in rt.api.envs], [1.0] + [1.0, 1.5, 1.5, 1.5] * 3
                )
                self.assertEqual(summary["results"]["clean"]["token"]["paired"]["retention"], 1.0)
                self.assertTrue(all(env.events[-1] == "closed" for env in rt.api.envs))
                args.resume = True
                self.assertEqual(evaluate.panel(args, rt, asset), summary)
                self.assertEqual(len(rt.api.envs), 13)
                asset.model_id = digest("swapped")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    evaluate.panel(args, rt, asset)
                asset.model_id = digest("model")
                (args.out / "DEV-0-0-clean-A.json").write_text('{"row":{},"digest":"wrong"}')
                with self.assertRaisesRegex(ValueError, "damaged"):
                    evaluate.panel(args, rt, asset)

    def test_cli(self):
        with patch("revla.evaluate.load_runtime") as load, redirect_stdout(io.StringIO()) as buf:
            evaluate.main(["--suite", "libero_spatial", "--plan"])
            self.assertEqual(json.loads(buf.getvalue())["steps"], 220)
            load.assert_not_called()
        for bad in (
            ["--modes", "pooled"],
            ["--tasks", "1", "1"],
            ["--modes", "token", "--cal-trials", "0"],
            ["--trials", "-1"],
        ):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                evaluate.parse(["--suite", "libero_goal", "--plan", *bad])

    def test_local_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "model").mkdir()
            (base / "model/config.json").write_text("{}")
            (base / "model/weights.safetensors").write_bytes(b"fixture")
            (base / "stats.json").write_text('{"libero_goal":{"action":{},"proprio":{}}}')
            module = torch.nn.Linear(2, 2)
            torch.save({"module." + k: v for k, v in module.state_dict().items()}, base / "head.pt")
            copy = restore(torch.nn.Linear(2, 2), base / "head.pt")
            torch.testing.assert_close(copy.weight, module.weight)
            cfg = base / "settings.json"
            cfg.write_text(
                json.dumps(
                    {
                        "libero_goal": dict(
                            base="model",
                            action_head="head.pt",
                            proprio="head.pt",
                            statistics="stats.json",
                            unnorm_key="libero_goal",
                        )
                    }
                )
            )
            first = inventory(cfg, "libero_goal", False)
            self.assertIsNone(first.corrector_id)
            (base / "model/weights.safetensors").write_bytes(b"changed")
            self.assertNotEqual(first.model_id, inventory(cfg, "libero_goal", False).model_id)
            with self.assertRaises(KeyError):
                inventory(cfg, "libero_goal", True)
