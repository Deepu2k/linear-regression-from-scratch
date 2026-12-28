"""The charts: loss curves, predicted vs actual, residuals."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from linreg.model import GDResult  # noqa: E402

INK, MUTED, BLUE, ORANGE, GREY = "#1f2937", "#6b7280", "#2563eb", "#ea580c", "#9ca3af"
LR_COLORS = ["#93c5fd", "#2563eb", "#1e3a8a", ORANGE]


def _style(ax, title: str, subtitle: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=20 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def loss_curves(runs: dict[float, GDResult], best_loss: float, limit: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    for (lr, run), color in zip(sorted(runs.items()), LR_COLORS, strict=False):
        excess = np.array(run.losses) - best_loss  # distance from the best possible loss
        epochs = np.arange(len(excess))
        if run.diverged:
            label = f"learning rate {lr:.2f} (above the {limit:.2f} limit): diverges"
        elif run.converged:
            label = f"learning rate {lr:g}: settles after {run.epochs:,} steps"
        else:
            label = f"learning rate {lr:g}: still going after {run.epochs:,} steps"
        ax.plot(epochs, np.maximum(excess, 1e-9), color=color, linewidth=1.8, label=label)
    ax.set_yscale("log")
    ax.set_xlim(0, 400)
    ax.set_ylim(1e-6, 1e4)
    ax.set_xlabel("step (epoch)", fontsize=8, color=MUTED)
    ax.set_ylabel("training MSE above the best possible (log)", fontsize=8, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    _style(ax, "Loss curve: how fast gradient descent gets there", "Same data, four learning rates")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def predicted_vs_actual(actual, predicted, flagged, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 6), dpi=150)
    top = max(actual.max(), predicted.max()) * 1.05
    ax.plot([0, top], [0, top], color=INK, linewidth=0.8, linestyle="--", label="perfect prediction")
    ax.scatter(
        predicted[~flagged], actual[~flagged], s=8, color=BLUE, alpha=0.35, linewidths=0, label="trips"
    )
    ax.scatter(
        predicted[flagged], actual[flagged], s=22, color=ORANGE, marker="x", linewidths=1.2,
        label="0 miles or under a minute",
    )  # fmt: skip
    if np.sum(actual == 52.0) >= 5 and top > 60:
        ax.annotate(
            "JFK flat fare: $52 whatever\nthe meter would have said",
            xy=(58, 52.5), xytext=(64, 36), fontsize=8, color=INK,
            arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 0.8},
        )  # fmt: skip
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("predicted fare ($)", fontsize=8, color=MUTED)
    ax.set_ylabel("actual fare ($)", fontsize=8, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax, title, "Test trips the model never saw. Points on the dashed line are exact")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def residuals(distance, residual, path: Path) -> Path:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    left.axhline(0, color=INK, linewidth=0.8)
    left.scatter(distance, residual, s=8, color=BLUE, alpha=0.35, linewidths=0)
    edges = np.array([0, 1, 2, 3, 5, 8, 12, 16, 22, 40])
    mids, means = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (distance >= lo) & (distance < hi)
        if m.sum() >= 5:
            mids.append(distance[m].mean())
            means.append(residual[m].mean())
    left.plot(mids, means, color=ORANGE, linewidth=2, marker="o", markersize=4, label="average miss")
    left.set_ylim(-30, 30)
    left.set_xlabel("trip distance (miles)", fontsize=8, color=MUTED)
    left.set_ylabel("actual − predicted ($)", fontsize=8, color=MUTED)
    left.legend(fontsize=8, frameon=False, loc="lower left")
    _style(left, "Residuals by distance", "Above 0: fare higher than predicted. Long trips fall below")

    clipped = np.clip(residual, -10, 10)
    right.hist(clipped, bins=np.linspace(-10, 10, 41), color=BLUE, alpha=0.8)
    right.axvline(0, color=INK, linewidth=0.8)
    right.set_xlabel("actual − predicted ($, clipped at ±10)", fontsize=8, color=MUTED)
    right.set_ylabel("trips", fontsize=8, color=MUTED)
    inside = np.mean(np.abs(residual) <= 1) * 100
    _style(right, "Residual spread", f"{inside:.0f}% of trips within $1")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def learning_curve_plot(points, path: Path) -> Path:
    """Training and test error against the number of training trips (log scale)."""
    n = np.array([p.n for p in points])
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ax.fill_between(
        n, [p.test_mae_p10 for p in points], [p.test_mae_p90 for p in points], color=BLUE, alpha=0.12,
        linewidth=0, label="test error, 10th–90th percentile of random draws",
    )  # fmt: skip
    ax.plot(n, [p.test_mae for p in points], color=BLUE, linewidth=2, marker="o", markersize=4,
            label="test error (trips it never saw)")  # fmt: skip
    ax.plot(n, [p.train_mae for p in points], color=ORANGE, linewidth=2, marker="o", markersize=4,
            label="training error (trips it learned from)")  # fmt: skip
    ax.set_xscale("log")
    ticks = [t for t in (3, 10, 30, 100, 300, 1000, 3000) if n[0] <= t < n[-1]] + [int(n[-1])]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0, max(1.6, max(p.test_mae_p90 for p in points[1:]) * 1.1))
    ax.set_xlabel("number of training trips (log scale)", fontsize=8, color=MUTED)
    ax.set_ylabel("typical miss, MAE ($)", fontsize=8, color=MUTED)
    ax.annotate(
        f"{n[0]} trips: fits them perfectly,\nbut misses new ones", xy=(n[0], points[0].train_mae),
        xytext=(n[0] * 1.6, 1.25), fontsize=8, color=INK,
        arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 0.8},
    )  # fmt: skip
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    _style(ax, "Learning curve: more data stops helping early", "Median of 30 random draws per size")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    return np.array([np.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))])


def minibatch_curves(runs: dict, best_loss: float, path: Path) -> Path:
    """Two panels: batch size (full vs mini-batch), and shrinking the learning rate (stochastic).

    `runs` maps the labels used in __main__.MB_CONFIGS to MiniBatchResult. Raw losses are drawn faint;
    the bold line is a rolling median over one pass, so the trend shows through the noise.
    """
    panels = [
        ("Bigger steps or more of them?", [("full batch", GREY), ("mini-batch of 32", BLUE)]),
        ("One trip at a time: let the rate shrink", [("stochastic (1 trip)", ORANGE),
                                                     ("stochastic, shrinking rate", "#16a34a")]),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    for ax, (title, items) in zip(axes, panels, strict=True):
        for label, color in items:
            run = runs[label]
            excess = np.maximum(np.array(run.losses) - best_loss, 1e-6)
            per_pass = max(1, round((len(excess) - 1) / run.epochs_seen[-1]))
            ax.plot(run.epochs_seen, excess, color=color, linewidth=0.6, alpha=0.3)
            ax.plot(run.epochs_seen, _rolling_median(excess, per_pass), color=color, linewidth=2,
                    label=f"{label}: {run.updates:,} steps")  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1e3)
        ax.set_xlim(0, run.epochs_seen[-1])
        ax.set_xlabel("passes over the training trips (epochs)", fontsize=8, color=MUTED)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        _style(ax, title, "Faint: every measurement. Bold: running median")
    axes[0].set_ylabel("training MSE above the best possible (log)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
