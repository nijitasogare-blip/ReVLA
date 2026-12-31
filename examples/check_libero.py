"""Check real LIBERO initial states and rendering, without loading a policy."""

from contextlib import closing

import numpy as np

from revla.episode import HORIZONS
from revla.intervention import require
from revla.oft import scene_view
from revla.runtime import initial_states


def main():
    from experiments.robot.libero import run_libero_eval as api
    from libero.libero import benchmark

    for name, limit in HORIZONS.items():
        suite = benchmark.get_benchmark_dict()[name]()
        require(api.TASK_MAX_STEPS[name] == limit and suite.n_tasks == 10, "suite mismatch")
        matrices = [initial_states(suite, task) for task in range(suite.n_tasks)]
        require(all(len(m) > 0 for m in matrices), "empty task")
        task = suite.get_task(0)
        with closing(api.get_libero_env(task, "openvla", resolution=256)[0]) as env:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(matrices[0][0].copy())
            for _ in range(10):
                obs, _, done, _ = env.step(api.get_libero_dummy_action("openvla"))
                require(not done, "early termination during settling")
            images = []
            for scene in ("clean", "255", "200"):
                out, _ = api.prepare_observation(scene_view(obs, scene), 224)
                require(out["state"].shape == (8,) and np.isfinite(out["state"]).all(), "state")
                pair = np.stack([out["full_image"], out["wrist_image"]])
                require(pair.shape == (2, 224, 224, 3), "camera shapes")
                for previous in images:
                    require(all(np.any(a != b) for a, b in zip(previous, pair)), "unchanged camera")
                images.append(pair)
        print(
            f"{name}: {sum(map(len, matrices))} states; task 0 reset, settling and views OK",
            flush=True,
        )


if __name__ == "__main__":
    main()
