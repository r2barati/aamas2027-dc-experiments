"""Draws Figure 1 of the paper from the result files: headroom, known before training, against the gain.

python figure.py            writes figure.pdf and figure.png

The points are those of the paper; the paper uses another font.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.statistics import text_order
from common.tables import read_table
from sales.run import by_product

HERE = Path(__file__).parent
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "0.35"
DOT = dict(s=6, c=BLUE, lw=0, alpha=0.75)
RING = dict(s=8, facecolors="none", edgecolors=ORANGE, lw=0.6)
random = np.random.default_rng(3)


def sixths(headroom):
    return np.array_split(np.argsort(headroom, kind="stable"), 6)


def exam_groups():
    """Six groups of problems. Intervals: problems and topics drawn together."""
    problems, lines = (read_table(HERE / f"exams/results/{n}.csv") for n in ("problems", "gains_by_topic"))
    order = text_order(problems["problem"])
    headroom, points = problems["headroom"][order], []
    gain = lines["gain_trained"].reshape(len(order), -1)[order]
    topics = gain.shape[1]
    for group in sixths(headroom):
        group = np.sort(group)
        draws = [
            gain[np.ix_(random.choice(group, len(group)), random.integers(0, topics, topics))].mean()
            for _ in range(2000)
        ]
        points.append((headroom[group].mean(), gain[group].mean(), *np.quantile(draws, [0.025, 0.975])))
    return np.array(points).T


def sales_groups():
    """Six groups of products, weighted by the expected return without reports. Intervals: items drawn, so
    that the same item in different states stays together."""
    products, points = by_product(read_table(HERE / "sales/results/simulated_reports.csv")), []
    weight, headroom, gain = (products[name] for name in ("without_reports", "headroom", "gain"))
    names, place = np.unique(products["item"], return_inverse=True)
    for group in sixths(headroom):
        here = np.zeros(len(weight))
        here[group] = weight[group]
        draws = random.multinomial(len(names), np.full(len(names), 1 / len(names)), 2000)
        top, bottom = np.bincount(place, gain * here), np.bincount(place, here)
        spread = np.quantile((draws @ top) / (draws @ bottom), [0.025, 0.975])
        points.append((np.average(headroom, weights=here), top.sum() / bottom.sum(), *spread))
    return np.array(points).T


def main():
    stock, machine, tools = (
        read_table(HERE / name)
        for name in ("stock/results/exact.csv", "machine/results/machine.csv", "tools/results/tools.csv")
    )
    bound = 100 * tools["guaranteed_3000"] / tools["seeing_all_3000"]
    tool_gain, two = 100 * tools["gain_trained_3000"] / tools["seeing_all"], tools["tools"] == 2
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7})
    figure, axes = plt.subplots(1, 5, figsize=(9, 1.7))
    axes[0].scatter(stock["headroom"], stock["gain"], **{**DOT, "s": 4, "alpha": 0.5})
    axes[1].scatter(machine["headroom"], machine["gain_small_selector"], label="weak training", **RING)
    axes[1].scatter(machine["headroom"], machine["gain"], label="good training", **DOT)
    axes[2].scatter(bound[two], tool_gain[two], label="2 tools", **DOT)
    axes[2].scatter(bound[~two], tool_gain[~two], label="6 tools", **RING)
    for axis in axes[1:3]:
        axis.legend(frameon=False, fontsize=6, loc="upper left", handletextpad=-0.2, borderpad=0)
    ends = [2.2, machine["headroom"].max() * 1.05, bound.max() * 1.05]
    for axis, (x, y, low, high) in zip(axes[3:], (exam_groups(), sales_groups())):
        axis.errorbar(x, y, [y - low, high - y], fmt="o", ms=3, lw=0.9, color=BLUE)
        ends.append(max(x.max(), high.max()) * 1.05)
    titles = ("(a) Stock", "(b) Machine", "(c) From logs alone", "(d) Language models", "(e) Recorded sales")
    for axis, title, end in zip(axes, titles, ends):
        axis.set_title(title, fontsize=8, loc="left")
        axis.plot([0, end], [0, end], color=GREY, lw=0.8, zorder=0)
        axis.axhline(0, color=".75", lw=0.5, zorder=0)
        axis.set_xlim(-0.04 * end, end)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Gain over best plan")
    figure.supxlabel("Headroom, known beforehand", fontsize=8)
    figure.tight_layout(pad=0.3)
    for ending in ("pdf", "png"):
        figure.savefig(f"figure.{ending}", dpi=200)
    print("wrote figure.pdf and figure.png")


if __name__ == "__main__":
    main()
