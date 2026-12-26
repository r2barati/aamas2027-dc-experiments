"""Rank correlation, 95% intervals by resampling, and groups of equal size."""

import numpy as np
from scipy.stats import spearmanr


def rank_correlation(x, y):
    return float(spearmanr(x, y)[0])


def interval(values):
    """The middle 95% of resampled values."""
    low, high = np.nanquantile(values, [0.025, 0.975])
    return float(low), float(high)


def text_order(numbers):
    """Positions that sort problems as text: 0, 1, 10, 100, 11, ... The intervals in the paper were drawn
    with the problems in this order. Another order gives other draws and moves an end by up to 0.1."""
    return np.argsort([str(number) for number in numbers], kind="stable")


def thirds(x):
    """Positions of the lowest, middle and highest third of x."""
    return np.array_split(np.argsort(x, kind="stable"), 3)


def mean_and_margin(x):
    """Mean and 1.96 standard errors."""
    return [float(x.mean()), float(1.96 * x.std() / len(x) ** 0.5)]


def show(low_high, digits=2):
    return f"[{low_high[0]:.{digits}f}, {low_high[1]:.{digits}f}]"
