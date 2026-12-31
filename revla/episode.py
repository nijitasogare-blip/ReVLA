"""Episode records and suite-specific validation for LIBERO."""

import math
import re
from dataclasses import asdict, dataclass

from .intervention import Mode, actions, apply, check_record, fingerprint, require

HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def is_hash(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


@dataclass(frozen=True)
class Spec:
    protocol: str  # manifest digest including versions, calibration, seeds and thresholds
    stage: str
    run: str  # matched repeat ID, not a process ID
    scene: str
    arm: str
    task: int
    trial: int
    init: str
    model: str  # digest of complete anchor bundle, including action head
    corrector: str | None
    threshold: float | None = None
    suite: str = "libero_object"

    def __post_init__(self):
        require(self.suite in HORIZONS, "unknown suite")
        require(
            all(is_hash(x) for x in (self.protocol, self.model, self.init)),
            "missing artifact digest",
        )
        require(
            self.stage in ("ENG", "CAL", "DEV", "TEST")
            and isinstance(self.run, str)
            and self.run.strip(),
            "stage/run",
        )
        require(
            type(self.task) is int
            and 0 <= self.task < 10
            and type(self.trial) is int
            and self.trial >= 0,
            "task/trial",
        )
        require(self.scene in ("clean", "255", "200"), "scene")
        legal = ("BASE", "A", "B", "W", "T", "P") if self.scene == "clean" else ("U", "W", "T", "P")
        require(self.arm in legal and (self.arm != "BASE" or self.stage == "ENG"), "arm/scene")
        require(self.stage != "CAL" or self.arm in ("A", "B"), "CAL is clean A/B only")
        require(
            is_hash(self.corrector) if self.mode.enabled else self.corrector is None,
            "mode/load digest mismatch",
        )

    @property
    def mode(self):
        return Mode(
            {"W": "always", "T": "token", "P": "pooled"}.get(self.arm, "off"), self.threshold
        )

    @property
    def key(self):
        return (
            self.protocol,
            self.suite,
            self.stage,
            self.run,
            self.scene,
            self.arm,
            self.task,
            self.trial,
            self.init,
        )


class Episode:
    """Adapter must observe projector → decoded chunk → actual environment steps in sequence."""

    def __init__(
        self,
        spec,
        *,
        execution_id,
        reset_hash,
        observed_init,
        observed_model,
        observed_corrector,
        actual_scene,
        env_seed=0,
        policy_seed=7,
    ):
        require(
            (spec.init, spec.model, spec.corrector, spec.scene)
            == (observed_init, observed_model, observed_corrector, actual_scene),
            "observed configuration diverged",
        )
        require((env_seed, policy_seed) == (0, 7) and is_hash(reset_hash), "reset/seed")
        require(isinstance(execution_id, str) and execution_id.strip(), "independent execution ID")
        self.spec = spec
        self.row = dict(
            spec=asdict(spec),
            execution=execution_id,
            reset=reset_hash,
            env_seed=env_seed,
            policy_seed=policy_seed,
            actual_scene=actual_scene,
            calls=[],
        )
        self.pending = None
        self.closed = False

    def capture(self, before, after, record):
        """Compatible with projector_bridge. Only scalar summaries survive this callback."""
        require(not self.closed and self.pending is None, "multiple projector calls per action")
        require(before.shape == after.shape, "projector shape changed")
        check_record(self.spec.mode, record)
        self.pending = dict(record)

    def cpu_project(self, tokens, corrector):
        out, record = apply(self.spec.mode, tokens, corrector)
        self.capture(tokens, out, record)
        return out

    def decoded(self, input_id, commands):
        require(
            not self.closed and self.pending is not None and is_hash(input_id),
            "missing projector/input",
        )
        a = actions(commands)
        require(len(a) == 8, "expected full 8-step planned chunk")
        calls = self.row["calls"]
        require(len(calls) < math.ceil(HORIZONS[self.spec.suite] / 8), "too many calls")
        calls.append(
            dict(
                self.pending,
                index=len(calls),
                input_id=input_id,
                action=a.tolist(),
                action_hash=fingerprint(a),
            )
        )
        self.pending = None

    def finish(self, *, success, policy_steps, env_steps, external_calls, exception=None):
        require(not self.closed, "already closed")
        self.closed = True
        require(self.pending is None, "incomplete decision")
        calls = self.row["calls"]
        for i, c in enumerate(calls):
            c["executed"] = min(8, policy_steps - 8 * i)
        self.row.update(
            success=success,
            policy_steps=policy_steps,
            env_steps=env_steps,
            n_calls=external_calls,
            exception=exception,
            applied=sum(x["decision"] == "apply" for x in calls),
            skipped=sum(x["decision"] == "skip" for x in calls),
            first_write=next((i for i, x in enumerate(calls) if x["decision"] == "apply"), None),
        )
        validate(self.row, self.spec)
        return self.row


def validate(row, expected):
    spec = Spec(**row["spec"])
    require(spec == expected, "manifest mismatch")
    require(
        row["actual_scene"] == spec.scene and (row["env_seed"], row["policy_seed"]) == (0, 7),
        "scene or seed drift",
    )
    require(
        is_hash(row["reset"]) and isinstance(row["execution"], str) and row["execution"].strip(),
        "reset metadata",
    )
    require(
        row["exception"] is None and type(row["success"]) is bool, "exception or missing outcome"
    )
    n = row["policy_steps"]
    calls = row["calls"]
    mode = spec.mode
    require(
        all(
            type(row[k]) is int
            for k in ("policy_steps", "env_steps", "n_calls", "applied", "skipped")
        ),
        "counter type",
    )
    horizon = HORIZONS[spec.suite]
    require(
        0 < n <= horizon and (row["success"] or n == horizon) and row["env_steps"] == n + 10,
        "zero step, truncation or wait mismatch",
    )
    require(len(calls) == row["n_calls"] == math.ceil(n / 8), "policy call mismatch")
    writes = []
    skips = 0
    for i, c in enumerate(calls):
        require(
            c["index"] == i and is_hash(c["input_id"]) and c["executed"] == min(8, n - 8 * i),
            "call or prefix",
        )
        check_record(mode, c)
        a = actions(c["action"])
        require(len(a) == 8 and fingerprint(a) == c["action_hash"], "action checksum")
        if c["decision"] == "apply":
            writes.append(i)
        if c["decision"] == "skip":
            skips += 1
    require((len(writes), skips) == (row["applied"], row["skipped"]), "gate accounting")
    require(row["first_write"] == (writes[0] if writes else None), "first write")
    return spec


def manifest(specs):
    result = {}
    for spec in specs:
        require(spec.key not in result, "duplicate planned key")
        result[spec.key] = spec
    require(result, "empty manifest")
    return result


def collect(rows, plan, *, complete=True):
    found = {}
    executions = set()
    for row in rows:
        k = Spec(**row["spec"]).key
        require(k in plan and k not in found, "unexpected or duplicate result")
        validate(row, plan[k])
        require(row["execution"] not in executions, "execution reused")
        found[k] = row
        executions.add(row["execution"])
    require(not complete or found.keys() == plan.keys(), "incomplete matrix")
    return found
