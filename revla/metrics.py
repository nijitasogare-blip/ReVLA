"""Task recovery, conditional clean retention and matched write budgets."""

from math import isfinite

from .intervention import require


def retention(reference, comparison):
    """Compare binary outcomes keyed by the same initial states; never drop missing pairs."""
    require(reference and reference.keys() == comparison.keys(), "unmatched states")
    require(
        all(
            type(x) in (int, bool) and x in (0, 1)
            for panel in (reference, comparison)
            for x in panel.values()
        ),
        "nonbinary outcome",
    )
    kept = sum(reference[k] and comparison[k] for k in reference)
    n = sum(reference.values())
    return dict(
        kept=kept,
        reference=n,
        lost=n - kept,
        gained=sum(comparison.values()) - kept,
        retention=kept / n if n else None,
    )


def recovery(tasks, trials=10):
    """Per-task (pixel, representation, nominal pixel-only) -> counts and matching bounds."""
    rows = list(tasks)
    require(rows and type(trials) is int and trials > 0, "invalid panel")
    for x, r, u in rows:
        require(
            all(type(t) is int and 0 <= t <= trials for t in (x, r, u))
            and max(0, x - r) <= u <= min(x, trials - r),
            "impossible within-task overlap",
        )
    pixel, rep, unique = map(sum, zip(*rows))
    diff = rep - pixel
    bounds = (sum(max(0, x - r) for x, r, _ in rows), sum(min(x, trials - r) for x, r, _ in rows))
    return dict(
        trials=len(rows) * trials,
        pixel=pixel,
        representation=rep,
        delta_pp=100 * diff / (len(rows) * trials),
        pixel_only=unique,
        representation_only=unique + diff,
        pixel_bounds=bounds,
        representation_bounds=tuple(b + diff for b in bounds),
        higher=sum(r > x for x, r, _ in rows),
        lower=sum(r < x for x, r, _ in rows),
        tied=sum(r == x for x, r, _ in rows),
    )


def write_gap(observations, token_threshold, pooled_threshold):
    """Offline, one task. Each row is (token score, pooled score, relative edit norm)."""
    rows = list(observations)
    require(
        rows
        and all(len(row) == 3 for row in rows)
        and all(isfinite(x) and x >= 0 for row in rows for x in row),
        "invalid observations",
    )
    thresholds = (token_threshold, pooled_threshold)
    require(all(isfinite(t) and t >= 0 for t in thresholds), "invalid threshold")
    counts = [sum(row[j] >= t for row in rows) for j, t in enumerate(thresholds)]

    def cost(j, k):
        order = sorted(rows, key=lambda row: row[j], reverse=True)
        if 0 < k < len(rows) and order[k - 1][j] == order[k][j]:
            raise ValueError("tie at matched budget boundary")
        return 100 * sum(row[2] for row in order[:k]) / len(rows)

    k = min(counts)
    return dict(
        token=counts[0],
        pooled=counts[1],
        original_pp=cost(0, counts[0]) - cost(1, counts[1]),
        matched_pp=cost(0, k) - cost(1, k),
    )
