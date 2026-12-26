"""Forecasts of a selector's gain that can be read off the logs before training."""

import numpy as np

from guarantee.bound import headroom_bound, recorded_rewards


def cheaper_forecasts(quality, reading, reward):
    """Simple numbers from the same logs.

    seeing_all   what an agent earns that knows every quality (the unit of all numbers)
    hindsight    that value minus the best plan
    results      the best reward of each step, known in advance, minus the best plan
    one_use      what a single use now is worth
    uncertainty  how uncertain a tool's quality is, times how much it matters
    spread       standard deviation of the rewards
    """
    episodes, _, tools = quality.shape
    paid = recorded_rewards(reading, reward)
    combination = quality @ (2 ** np.arange(tools))
    seeing = 0
    for c in np.unique(combination):
        here = combination == c
        seeing = seeing + paid[here].mean(0).max() * here.sum()
    seeing = seeing / episodes
    plan = paid.mean(0).max(1).sum()
    mean = np.array([[paid[..., k][quality[..., k] == h].mean() for h in (0, 1)] for k in range(tools)])
    start = quality[:, 0].mean(0)
    return dict(
        seeing_all=float(seeing),
        hindsight=float(seeing - plan),
        results=float(paid.max(2).sum(1).mean() - plan),
        one_use=float(max(paid[:, 0].mean(0).max(), 0)),
        uncertainty=float(((start * (1 - start)) ** 0.5 * (mean[:, 1] - mean[:, 0])).mean()),
        spread=float(paid[..., :tools].std((0, 1)).mean()),
    )


def forecasts_from_logs(quality, reading, reward):
    return {
        **headroom_bound(quality, reading, reward),
        **cheaper_forecasts(quality, reading, reward),
    }
