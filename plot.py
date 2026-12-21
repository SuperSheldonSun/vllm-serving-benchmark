"""Draw the two README figures from benchmark CSVs. No GPU required."""

import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

BLUE = "#2059BF"
SLATE = "#AABBCD"
INK = "#182D46"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def panels(titles):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.55))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.21, top=0.82, wspace=0.23)
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", color=INK, size=13, weight="semibold", pad=14)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors="#455970", labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4EAF1", lw=0.8)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return fig, axes


def draw(root, ttft=1000, tpot=50):
    sweep = read(root / "sweep.csv")
    caps = [int(r["concurrency"]) for r in sweep]
    x = range(len(caps))
    rates = [float(r["tok_s"]) for r in sweep]
    latencies = [float(r["worst_p99_ttft_ms"]) for r in sweep]
    eligible = [
        i
        for i, r in enumerate(sweep)
        if latencies[i] <= ttft and float(r["worst_p99_tpot_ms"]) <= tpot
    ]
    fig, axes = panels(["Output tokens / s", "p99 time to first token (ms)"])
    for ax, values in zip(axes, [rates, latencies], strict=True):
        ax.plot(x, values, color=BLUE, lw=2.3, marker="o", ms=6, mec="white")
        ax.set_xticks(x, caps)
        ax.set_xlabel("Concurrent requests", color=INK, labelpad=8)
        ax.set_xlim(-0.25, len(caps) - 0.65)
        ax.set_ylim(0, max(values) * 1.21)
        if eligible:
            i = max(eligible, key=rates.__getitem__)
            ax.scatter(
                i, values[i], s=90, facecolor="white", edgecolor=BLUE, lw=2, zorder=4
            )
            ax.annotate(
                f"{values[i]:,.0f}",
                (i, values[i]),
                xytext=(-3, 14),
                textcoords="offset points",
                ha="right",
                color=BLUE,
                weight="bold",
            )
        ax.annotate(
            f"{values[-1]:,.0f}",
            (len(caps) - 1, values[-1]),
            xytext=(3, 9),
            textcoords="offset points",
            ha="right",
            color=BLUE,
            weight="bold",
        )
    if 0 < ttft < max(latencies):
        axes[1].axhline(ttft, color="#78879B", lw=1, ls=(0, (4, 4)), zorder=1)
    fig.savefig(root / "concurrency.png", dpi=200)
    plt.close(fig)

    rows = [r for r in read(root / "summary.csv") if r["kind"] == "prefix"]
    levels = sorted({int(r["shared"]) for r in rows})
    fig, axes = panels(["Output tokens / s", "p99 time to first token (ms)"])
    for ax, field in zip(axes, ["tok_s", "p99_ttft_ms"], strict=True):
        for enabled, offset, color in [(False, -0.17, SLATE), (True, 0.17, BLUE)]:
            values = [
                median(
                    float(r[field])
                    for r in rows
                    if int(r["shared"]) == k and r["apc"] == str(enabled)
                )
                for k in levels
            ]
            bars = ax.bar(
                [i + offset for i in range(len(levels))],
                values,
                width=0.29,
                color=color,
                label="APC on" if enabled else "APC off",
            )
            ax.bar_label(
                bars,
                labels=[f"{v:,.0f}" for v in values],
                padding=4,
                color=INK,
                fontsize=10,
            )
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
        ax.set_xticks(range(len(levels)), [f"{k:,}" for k in levels])
        ax.set_xlabel("Shared input tokens", color=INK, labelpad=8)
    axes[0].legend(
        loc="lower right",
        bbox_to_anchor=(1.04, 1.04),
        ncol=2,
        frameon=False,
        handlelength=1,
        columnspacing=1,
        labelcolor=INK,
    )
    fig.savefig(root / "prefix.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "data")
