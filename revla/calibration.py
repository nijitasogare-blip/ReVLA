"""Task- and episode-balanced empirical quantiles for clean query scores."""

from collections import Counter
from fractions import Fraction

from .intervention import finite, require

LEVEL = Fraction(95, 100)


def _vector(values, label):
    require(
        not isinstance(values, (str, bytes, dict)) and hasattr(values, "__iter__"),
        "%s: expected a sequence of scores" % label,
    )
    vals = list(values)
    require(len(vals) > 0, "%s: nonempty score vector required" % label)
    out = []
    for x in vals:
        require(finite(x) and x >= 0.0, "%s: finite nonnegative score required" % label)
        out.append(float(x))
    return out


def _quantile_summary(episodes, *, tasks=None):
    """Internal full quantile summary with exact weights and tie diagnostics."""
    eps = [_vector(v, "episode %d" % i) for i, v in enumerate(episodes)]
    require(len(eps) > 0, "empty calibration")
    if tasks is None:
        total = len(eps)
        task_count = None
        pairs = []
        for vals in eps:
            w = Fraction(1, total * len(vals))
            pairs.extend((x, w) for x in vals)
    else:
        task_list = list(tasks)
        require(len(task_list) == len(eps), "tasks must align with episodes")
        require(
            all(type(t) is int and 0 <= t for t in task_list),
            "task ids must be nonnegative integers",
        )
        counts = Counter(task_list)
        J = len(counts)
        task_count = J
        pairs = []
        for vals, t in zip(eps, task_list):
            w = Fraction(1, J * counts[t] * len(vals))
            pairs.extend((x, w) for x in vals)
    require(
        sum((w for _, w in pairs), Fraction(0)) == Fraction(1),
        "query weights must sum to one",
    )
    cumulative = Fraction(0)
    threshold = None
    for value, weight in sorted(pairs, key=lambda item: item[0]):
        cumulative += weight
        if cumulative >= LEVEL:
            threshold = value
            break
    require(threshold is not None, "quantile not reached")
    write_rate = float(sum((w for x, w in pairs if x >= threshold), Fraction(0)))
    ties = float(sum((w for x, w in pairs if x == threshold), Fraction(0)))
    tie_count = sum(1 for x, _ in pairs if x == threshold)
    return {
        "threshold": float(threshold),
        "write_rate": write_rate,
        "ties": ties,
        "tie_count": tie_count,
        "episodes": len(eps),
        "queries": len(pairs),
        "task_count": task_count,
    }


def _public_quantile(summary):
    return {
        "threshold": summary["threshold"],
        "write_rate": summary["write_rate"],
        "ties": summary["ties"],
    }


def weighted95(episodes, *, tasks=None):
    """Weighted 95% threshold, legacy-compatible return shape.

    ``episodes`` is a nonempty sequence of nonempty score vectors.  If ``tasks``
    is omitted, episodes get equal weight (legacy ``replay.weighted95``).  If
    ``tasks`` is given, weights are ``1/(J*E_j*Q_je)``: each task 1/J, each
    episode within a task 1/(J*E_j), each query within an episode 1/(J*E_j*Q_je).
    Returns ``{'threshold','write_rate','ties'}`` with inclusive acceptance.
    """
    return _public_quantile(_quantile_summary(episodes, tasks=tasks))
