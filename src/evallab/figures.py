"""Report charts: one measure per panel, intervals always shown."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def _style(ax, title, xlabel):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d6d5d0")
    ax.grid(axis="x", color="#e7e6e2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)


def systems_plot(rows: list[dict], baseline: str, path: str):
    """rows: name, acc, acc_lo, acc_hi, hall, hall_lo, hall_hi."""
    names = [r["name"] for r in rows][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.55 * len(rows) + 1.6), dpi=150, sharey=True)
    fig.set_facecolor(SURFACE)
    for ax, key, title, color in [(axes[0], "acc", "Accuracy, all questions", BLUE),
                                  (axes[1], "hall", "Hallucination rate, unanswerable questions", ORANGE)]:
        for y, n in enumerate(names):
            r = next(r for r in rows if r["name"] == n)
            ax.plot([100 * r[key + "_lo"], 100 * r[key + "_hi"]], [y, y], color=color, linewidth=2, alpha=0.45)
            ax.plot(100 * r[key], y, "o", color=color, markersize=7 if n == baseline else 6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(f"{100 * r[key]:.0f}%", (100 * r[key], y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color=INK2)
        _style(ax, title, "% of questions (95% interval, clustered by article)")
        ax.set_ylim(-0.6, len(names) - 0.4)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([n + ("  (baseline)" if n == baseline else "") for n in names], color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
