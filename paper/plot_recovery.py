"""Rebuild the README chart from the historical task counts (requires matplotlib)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .report import report


def main():
    counts = report()["recovery"]
    ink, muted, teal, orange = "#16334B", "#485F74", "#00766D", "#B55318"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.65))
    fig.subplots_adjust(left=0.115, right=0.94, top=0.72, bottom=0.19, wspace=0.39)
    fig.text(0.025, 0.89, "Task success with the cue present", size=19, weight="bold", color=ink)
    fig.legend(
        handles=[
            Line2D([], [], linestyle="none", marker=shape, markersize=9, color=color, label=name)
            for shape, color, name in [
                ("s", orange, "Pixel repair"),
                ("o", teal, "Representation repair"),
            ]
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.968),
        ncol=2,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
        handletextpad=0.2,
        columnspacing=1,
    )
    suites = [("spatial", "Spatial"), ("object", "Object"), ("goal", "Goal"), ("10", "LIBERO-10")]
    for ax, level in zip(axes, (255, 200)):
        ax.set(xlim=(0, 100), ylim=(-0.55, 3.55), yticks=range(4), xticks=range(0, 101, 20))
        ax.set_yticklabels([s[1] for s in reversed(suites)], color=ink, fontsize=11)
        ax.tick_params(length=0, pad=9)
        ax.tick_params(axis="x", colors=muted)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2EAF0")
        ax.set_title(
            f"Gray level {level}", loc="left", color=ink, fontsize=13, fontweight="bold", pad=12
        )
        ax.text(
            1.045, 1.058, "Δ pp", transform=ax.transAxes, color=muted, weight="bold", ha="center"
        )
        for i, (suite, _) in enumerate(suites):
            row = counts[f"libero_{suite}@{level}"]
            x, r, y = row["pixel"], row["representation"], 3 - i
            ax.plot([x, r], [y, y], lw=4, color="#C7D6DE", solid_capstyle="round")
            for value, other, shape, color in [(x, r, "s", orange), (r, x, "o", teal)]:
                ax.plot(value, y, marker=shape, markersize=9, color=color)
                left = value < other
                ax.annotate(
                    str(value),
                    (value, y),
                    xytext=(-8 if left else 8, 0),
                    textcoords="offset points",
                    ha="right" if left else "left",
                    va="center",
                    color=color,
                    weight="bold",
                    size=11,
                )
            ax.text(
                104.5,
                y,
                f"{row['delta_pp']:+.0f}",
                ha="center",
                va="center",
                weight="bold",
                color=teal if r > x else orange,
                fontsize=11,
            )
    fig.text(
        0.025,
        0.04,
        "Success (%)   ·   100 trials per method and condition   ·   Δ = representation − pixel",
        size=11,
        color=muted,
    )
    fig.savefig(
        Path(__file__).resolve().parents[1] / "assets" / "recovery.png", dpi=160, facecolor="white"
    )


if __name__ == "__main__":
    main()
