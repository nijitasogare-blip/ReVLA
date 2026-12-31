"""Run one local OFT suite, with optional clean calibration before evaluation."""

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from .calibration import weighted95
from .episode import HORIZONS, Spec, validate
from .intervention import digest, encode, fingerprint, proposal, require
from .metrics import retention
from .oft import run_episode
from .runtime import initial_states, inventory, load_runtime


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=HORIZONS, required=True)
    parser.add_argument("--config", type=Path, help="local asset manifest")
    parser.add_argument("--out", type=Path, help="dedicated run directory")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0])
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--cal-trials", type=int, nargs="+", default=[])
    parser.add_argument("--scenes", choices=["clean", "255", "200"], nargs="+", default=["clean"])
    parser.add_argument(
        "--modes", choices=["off", "always", "token", "pooled"], nargs="+", default=["off"]
    )
    parser.add_argument("--nf4", action="store_true", help="use bitsandbytes NF4 rather than BF16")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan", action="store_true", help="print the panel without loading any assets"
    )
    args = parser.parse_args(argv)
    for items in (args.tasks, args.trials, args.cal_trials, args.scenes, args.modes):
        if len(set(items)) != len(items):
            parser.error("duplicate selection")
    if not all(0 <= i < 10 for i in args.tasks) or min(args.trials + args.cal_trials) < 0:
        parser.error("tasks must be in 0..9 and trial indices nonnegative")
    if set(args.trials) & set(args.cal_trials):
        parser.error("calibration and evaluation must be disjoint")
    if bool(set(args.modes) & {"token", "pooled"}) != bool(args.cal_trials):
        parser.error("provide --cal-trials exactly when using token or pooled")
    if not args.plan and not (args.config and args.out):
        parser.error("supply --config and --out or use --plan")
    return args


def plan(args):
    n = len(args.tasks)
    return dict(
        suite=args.suite,
        steps=HORIZONS[args.suite],
        tasks=args.tasks,
        trials=args.trials,
        cal_trials=args.cal_trials,
        scenes=args.scenes,
        modes=args.modes,
        nf4=args.nf4,
        evaluation_episodes=n * len(args.trials) * len(args.scenes) * len(args.modes),
        calibration_episodes=n * len(args.cal_trials),
    )


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_bytes(encode(value) + b"\n")
    pending.replace(path)


def panel(args, rt, assets):
    states = {}
    tasks = {}
    for task in args.tasks:
        tasks[task] = rt.benchmark.get_task(task)
        initial = initial_states(rt.benchmark, task)
        seen = set()
        for trial in args.cal_trials + args.trials:
            require(trial < len(initial), "trial index out of range")
            state = np.asarray(initial[trial]).copy()
            key = fingerprint(state)
            require(key not in seen, "duplicate initial state within a task")
            seen.add(key)
            states[task, trial] = state
    manifest = dict(
        plan(args),
        schema=2,
        model=assets.model_id,
        corrector=assets.corrector_id,
        unnorm_key=assets.key,
        env_seed=0,
        policy_seed=7,
        states=[[t, i, fingerprint(s)] for (t, i), s in states.items()],
        instructions=[tasks[t].language for t in args.tasks],
    )
    protocol = digest(manifest)
    root = args.out
    if args.resume:
        require(
            json.loads((root / "manifest.json").read_bytes()) == manifest,
            "resume manifest mismatch",
        )
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "manifest.json", manifest)
    # One writer at a time. An interrupted process leaves a visible lock for operator review.
    lock = root / "running.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        return run_panel(args, rt, assets, tasks, states, protocol)
    finally:
        lock.unlink()


def run_panel(args, rt, assets, tasks, states, protocol):
    reset_ids = {}

    def execute(task, trial, scene, arm, threshold=None, cal=False):
        state = states[task, trial]
        enabled = arm in ("W", "T", "P")
        spec = Spec(
            protocol,
            "CAL" if cal else "DEV",
            "1",
            scene,
            arm,
            task,
            trial,
            fingerprint(state),
            assets.model_id,
            assets.corrector_id if enabled else None,
            threshold,
            args.suite,
        )
        path = args.out / f"{spec.stage}-{task}-{trial}-{scene}-{arm}.json"
        if path.exists():
            require(args.resume, "unexpected existing record")
            saved = json.loads(path.read_bytes())
            row = saved["row"]
            require(saved["digest"] == digest(row), "damaged episode")
            validate(row, spec)
        else:
            scores = []

            def measure(index, bound, before, after):
                require(index == len(scores), "missing query")
                device = next(rt.corrector.parameters()).device
                _, token, pooled = proposal(before.to(device), rt.corrector)
                scores.append([token, pooled])

            def make_env():
                return rt.api.get_libero_env(tasks[task], rt.cfg.model_family, resolution=256)[0]

            row = run_episode(
                api=rt.api,
                cfg=rt.cfg,
                spec=spec,
                env_factory=make_env,
                initial_state=state,
                description=tasks[task].language,
                model=rt.model,
                processor=rt.processor,
                head=rt.head,
                proprio=rt.proprio,
                corrector=rt.corrector if enabled else None,
                loaded_model_hash=assets.model_id,
                loaded_corrector_hash=assets.corrector_id if enabled else None,
                execution_id=uuid4().hex,
                seed_policy=rt.api.set_seed_everywhere,
                snapshot=measure if cal else None,
            )
            if cal:
                row["scores"] = scores
        require(
            reset_ids.setdefault((task, trial), row["reset"]) == row["reset"],
            "reset mismatch across arms",
        )
        if cal:
            require(len(row["scores"]) == row["n_calls"], "incomplete calibration")
        if not path.exists():
            save(path, dict(row=row, digest=digest(row)))
        print(
            f"{path.stem} steps={row['policy_steps']} success={row['success']} writes={row['applied']}",
            flush=True,
        )
        return row

    calibration = {}
    if args.cal_trials:
        anchors = [
            execute(t, i, "clean", "A", cal=True) for t in args.tasks for i in args.cal_trials
        ]
        for j, mode in enumerate(("token", "pooled")):
            calibration[mode] = weighted95(
                [[s[j] for s in row["scores"]] for row in anchors],
                tasks=[row["spec"]["task"] for row in anchors],
            )
        save(args.out / "calibration.json", calibration)
    results = {}
    for scene in args.scenes:
        outcomes = {m: {} for m in args.modes}
        for task in args.tasks:
            for trial in args.trials:
                for mode in args.modes:
                    arm = {
                        "off": "A" if scene == "clean" else "U",
                        "always": "W",
                        "token": "T",
                        "pooled": "P",
                    }[mode]
                    threshold = calibration.get(mode, {}).get("threshold")
                    row = execute(task, trial, scene, arm, threshold)
                    outcomes[mode][task, trial] = row["success"]
        results[scene] = {}
        for mode, pairs in outcomes.items():
            stats = dict(
                trials=len(pairs),
                successes=sum(pairs.values()),
                success_rate=sum(pairs.values()) / len(pairs),
            )
            if scene == "clean" and mode != "off" and "off" in outcomes:
                stats["paired"] = retention(outcomes["off"], pairs)
            results[scene][mode] = stats
    summary = dict(protocol=protocol, suite=args.suite, calibration=calibration, results=results)
    save(args.out / "summary.json", summary)
    return summary


def main(argv=None):
    args = parse(argv)
    print(json.dumps(plan(args), indent=2), flush=True)
    if args.plan:
        return
    require(
        args.out.exists() == args.resume, "use a new directory, or --resume for an existing one"
    )
    assets = inventory(args.config, args.suite, args.modes != ["off"])
    runtime = load_runtime(args, assets)
    print(json.dumps(panel(args, runtime, assets), indent=2))


if __name__ == "__main__":
    main()
