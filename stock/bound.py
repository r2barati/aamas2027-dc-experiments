"""The guaranteed and the approximate bound on headroom for the stock problem, from logs in which the
regime, the demand and the answers of both reports are recorded for every week.

guaranteed_ceiling   as guarantee/bound.py, with the stock as a visible second state. Demand is left out of
                     the return, since no agent can change it; so the ceiling is one on minus the cost.
approximate_bound    the most that adapting can add to the fitted plan under any model that the logs do not
                     reject. Not proved: it may be too low.
"""

import numpy as np

from guarantee.bound import (
    CORNERS,
    LIBRARY,
    chance_interval,
    lower_envelope,
    mean_interval,
    one_sided_floor,
    pointer,
    switching_interval,
)
from stock.agents import NEVER, Planner, follow, play
from stock.likelihood import largest_within_the_logs
from stock.model import (
    DEMANDS,
    FIRST_STOCK,
    HIGHEST,
    LOWEST,
    STOCKS,
    WEEKS,
    Solver,
    replace,
)

MULTIPLIERS = np.array([0.0, 0.6, 1.4])


def count_logs(futures):
    regime, demand = futures.regime, futures.demand
    before, after = regime[:, :-1], regime[:, 1:]
    correct = futures.answer == regime[..., None]
    return dict(
        episodes=futures.count,
        demand=np.array([np.bincount(demand[regime == h], minlength=DEMANDS) for h in (0, 1)]).astype(float),
        rose=((before == 0) & (after == 1)).sum(),
        low=(before == 0).sum(),
        fell=((before == 1) & (after == 0)).sum(),
        high=(before == 1).sum(),
        started_high=regime[:, 0].sum(),
        correct=correct.sum((0, 1)),
        reports=regime.size,
    )


def confidence_box(counts, delta):
    levels = np.arange(DEMANDS).astype(float)
    error = delta / (2 * DEMANDS + 5 + len(counts["correct"]))
    low, high = chance_interval(counts["demand"], counts["demand"].sum(1, keepdims=True), error)
    start = chance_interval(counts["started_high"], counts["episodes"], error)
    return dict(
        low=low,
        high=high,
        mean=np.array([mean_interval(counts["demand"][h], levels, error) for h in (0, 1)]),
        rise=switching_interval(counts["rose"], counts["low"], error),
        fall=switching_interval(counts["fell"], counts["high"], error),
        start=[float(end) for end in start],
        accuracy=np.array(chance_interval(counts["correct"], counts["reports"], error)),
    )


def guaranteed_ceiling(box, problem, grid=21):
    """Minus the least average cost of any agent, at most, for every model in the box."""
    x, levels = np.linspace(0, 1, grid), np.arange(DEMANDS).astype(float)
    left = STOCKS[:, None] - np.arange(DEMANDS)
    income = -problem.holding * np.maximum(left, 0) - problem.shortage * np.maximum(-left, 0)
    next_stock = np.clip(left, LOWEST, HIGHEST) - LOWEST
    ends = np.array([box["low"], box["high"]])
    if_low = np.array([ends[a, 0] for a, _ in CORNERS]).T.copy()
    if_high = np.array([ends[b, 1] for _, b in CORNERS]).T.copy()
    high, low = x[:, None, None] * if_high, (1 - x)[:, None, None] * if_low
    after = high / np.maximum(high + low, 1e-300)
    places = []
    for rise in box["rise"]:
        for fall in box["fall"]:
            position = np.clip(after * (1 - fall) + (1 - after) * rise, 0, 1)
            places.append((np.minimum((position * (grid - 1)).astype(int), grid - 2), position * (grid - 1)))
    highest_mean, lowest_mean = box["mean"][:, 1].copy(), -box["mean"][:, 0]
    values = np.zeros((len(STOCKS), grid))
    first, second = np.zeros(grid), np.zeros(grid)

    for _ in range(WEEKS):
        span = 3 * (np.abs(income).max() + np.abs(values).max()) + 1
        later = None  # [stock, belief, demand, corner], largest over the switching rates
        for cell, position in places:
            weight = position - cell
            found = values[:, cell] * (1 - weight) + values[:, cell + 1] * weight
            later = found if later is None else np.maximum(later, found)
        ordered = np.zeros((len(STOCKS), grid))
        for y in range(len(STOCKS)):
            following = later[next_stock[y], :, np.arange(DEMANDS)].transpose(1, 0, 2)
            payoff = np.ascontiguousarray((high + low) * (income[y][:, None] + following))
            # the mean demand is bounded from above and from below; each gives a valid bound
            for sign, mean, out in ((1, highest_mean, first), (-1, lowest_mean, second)):
                LIBRARY.box_bounds(
                    grid,
                    DEMANDS,
                    pointer(payoff),
                    pointer(if_low),
                    pointer(if_high),
                    pointer(sign * levels),
                    pointer(x),
                    pointer(mean),
                    len(MULTIPLIERS),
                    pointer(MULTIPLIERS),
                    span,
                    pointer(out),
                )
            ordered[y] = np.minimum(first, second)
        ordered = np.maximum.accumulate(ordered[::-1], 0)[::-1]
        ordered = np.array([lower_envelope(x, row) for row in ordered])
        best = ordered.copy()
        for k, price in enumerate(problem.price):
            with_report = -np.inf
            for accuracy in box["accuracy"][:, k]:
                with_report = np.maximum(with_report, value_after_report(ordered, x, accuracy))
            best = np.maximum(best, with_report - price)
        values = np.array([lower_envelope(x, row) for row in best])
    return max(np.interp(box["start"], x, values[FIRST_STOCK - LOWEST]))


def value_after_report(values, x, accuracy):
    total = 0.0
    for says_high in (0, 1):
        if_high, if_low = (accuracy, 1 - accuracy) if says_high else (1 - accuracy, accuracy)
        chance = x * if_high + (1 - x) * if_low
        belief = x * if_high / np.maximum(chance, 1e-300)
        total = total + chance * np.array([np.interp(belief, x, row) for row in values])
    return total


# ------------------------------------------------------------------ fitted models


def as_chances(counts):
    """The logs as a list of count vectors, one for each unknown law, with half a count added to demand."""

    def two(total, part):
        return np.array([total - part, part], float)

    laws = [counts["demand"][0] + 0.5, counts["demand"][1] + 0.5]
    laws += [two(counts["low"], counts["rose"]), two(counts["high"], counts["fell"])]
    return laws + [two(counts["reports"], correct) for correct in counts["correct"]]


def problem_with(problem, laws):
    """The same costs and prices with other laws."""
    rise, fall = float(laws[2][1]), float(laws[3][1])
    return replace(
        problem,
        demand=np.array([laws[0], laws[1]]),
        rise=rise,
        fall=fall,
        high=rise / (rise + fall) if rise + fall > 0 else 0.5,
        accuracy=np.array([laws[4][1], laws[5][1]]),
    )


def fitted_problem(problem, counts):
    laws = [v / v.sum() if v.sum() else np.full(len(v), 1 / len(v)) for v in counts]
    return problem_with(problem, laws)


def approximate_bound(counts, problem, plan):
    """Percent of the return without reports. Returns the bound, and the headroom of the fitted model."""

    def headroom(laws):
        solver = Solver(problem_with(problem, laws), 41)
        return 100 * (solver.value() - solver.value(plan)) / solver.value(NEVER)

    return largest_within_the_logs(counts, headroom)


# ------------------------------------------------------------------ a floor for the best plan


def plan_floor(futures, episodes, problem, error):
    """A number above the best plan's true return (demand left out) with chance at most `error`. The first
    fifth of the logs fits the plan and its order rule; the rest shows what they would have earned."""
    first = episodes // 5
    fitted = fitted_problem(problem, as_chances(count_logs(futures.part(0, first, problem))))
    solver = Solver(fitted, 101)
    plan = solver.best_plan()[1]
    rest = futures.part(first, episodes, fitted)
    planner = Planner(solver, plan)

    # the order rule never goes above `top` nor orders up to less than `low`, so a week costs at most `worst`
    top = FIRST_STOCK
    while True:
        higher = max(top, int(planner.order_up_to[:, : top - LOWEST + 1].max()) + LOWEST)
        if higher == top:
            break
        top = higher
    low = int(planner.order_up_to[:, : top - LOWEST + 1].min()) + LOWEST
    worst = max(problem.holding * max(top, 0), problem.shortage * max(DEMANDS - 1 - low, 0))
    paid = sum(problem.price[k - 1] for k in plan if k)
    cost = play(rest, follow(plan), planner) - rest.demand.sum(1) + paid
    lowest = -WEEKS * worst
    assert cost.min() >= lowest - 1e-9 and cost.max() <= 1e-9
    return one_sided_floor(cost, lowest, 0.0, error) - paid
