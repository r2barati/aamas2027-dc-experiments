"""Theorem 2 of GUARANTEE.md: tools that fail together because of recorded events.

At every step an event of some kind happens (kind 0: nothing special). Given the kind, the tools
switch independently, each with its own rates for that kind. The kinds are on record in the logs; the
agent does not see them. If the agent is told every event as it happens, the tools are independent
again and the ceiling separates as before. The paper does not use this extension.
"""

import numpy as np

from guarantee.bound import (
    CORNERS,
    LIBRARY,
    MULTIPLIERS,
    lower_envelope,
    pointer,
)


def largest_average(values, weights):
    """Largest average of the rows of `values` over all chance vectors inside the box `weights` [row, 2].
    Start at the lower ends and give the rest to the largest rows."""
    left = np.full(values.shape[1], max(1 - weights[:, 0].sum(), 0))
    total = (weights[:, :1] * values).sum(0)
    order = np.argsort(-values, 0)
    room = weights[:, 1] - weights[:, 0]
    for q in range(len(values)):
        given = np.minimum(left, room[order[q]])
        total = total + given * np.take_along_axis(values, order[q : q + 1], 0)[0]
        left = left - given
    return total


def tool_value_with_events(box, weights, charges, x, told=False):
    """As `tool_value` and `tool_value_if_told` in bound.py, with one pair of switching rates for each
    kind of event: box["rates"] is a list of (recover interval, fail interval), `weights` holds the
    interval for the chance of each kind."""
    grid, levels, steps = len(x), len(box["reward"]), len(charges)
    reward = np.ascontiguousarray(box["reward"])
    ends = np.array([box["low"], box["high"]])
    if_bad = np.array([ends[a, 0] for a, _ in CORNERS]).T.copy()
    if_good = np.array([ends[b, 1] for _, b in CORNERS]).T.copy()
    good = x[:, None, None] * if_good
    bad = (1 - x)[:, None, None] * if_bad
    belief_after = good / np.maximum(good + bad, 1e-300)
    mean = box["mean"][:, 1].copy()
    average = (1 - x) * mean[0] + x * mean[1]
    values = np.zeros(grid)

    def following(belief):
        flat = np.asarray(belief).ravel()
        by_kind = []
        for recover, fail in box["rates"]:
            moved = [np.interp(flat * (1 - d) + (1 - flat) * u, x, values) for u in recover for d in fail]
            by_kind.append(np.max(moved, 0))
        return largest_average(np.array(by_kind), weights).reshape(np.shape(belief))

    for t in range(steps - 1, -1, -1):
        skip = following(x)
        if t == steps - 1:
            use = average
        elif told:
            end = following(np.array([0.0, 1.0]))
            use = average + (1 - x) * end[0] + x * end[1]
        else:
            payoff = (good + bad) * (reward[:, None] + following(belief_after))
            span = 3 * (np.abs(reward).max() + np.abs(values).max()) + 1
            use = np.zeros(grid)
            LIBRARY.box_bounds(
                grid,
                levels,
                pointer(payoff),
                pointer(if_bad),
                pointer(if_good),
                pointer(reward),
                pointer(x),
                pointer(mean),
                len(MULTIPLIERS),
                pointer(MULTIPLIERS),
                span,
                pointer(use),
            )
        values = lower_envelope(x, np.maximum(skip, use - charges[t]))
    return max(np.interp(box["start"], x, values))
