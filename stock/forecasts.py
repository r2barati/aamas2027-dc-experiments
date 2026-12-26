"""Forecasts of a selector's gain that need no training: from the known model, and from logs alone."""

import numpy as np

from stock.agents import NEVER
from stock.bound import (
    approximate_bound,
    as_chances,
    confidence_box,
    count_logs,
    fitted_problem,
    guaranteed_ceiling,
    plan_floor,
)
from stock.model import DEMANDS, WEEKS, Solver, value_when_regime_is_seen


def one_report(solver):
    """Value of the best single report, bought in a fixed week, in percent of the return without reports."""
    never = solver.value(NEVER)
    plans = [[0] * t + [report] + [0] * (WEEKS - 1 - t) for t in range(WEEKS) for report in (1, 2)]
    return 100 * max(max(solver.value(plan) for plan in plans) - never, 0) / never


def uncertainty(problem, high):
    """How uncertain the regime is, times how much it changes demand."""
    mean = problem.demand @ np.arange(DEMANDS)
    return (high * (1 - high)) ** 0.5 * (mean[1] - mean[0])


def forecasts_from_model(problem):
    """The same simple numbers when the true model is known."""
    high = problem.rise / (problem.rise + problem.fall)
    return dict(one_report=one_report(Solver(problem, 51)), uncertainty=uncertainty(problem, high))


def forecasts_from_logs(futures, episodes, problem):
    """All forecasts from the first `episodes` of the logs. `problem` gives only what is known without logs:
    costs and prices. The guarantee allows 5% error: 4% for the ceiling, 1% for the floor."""
    logs = count_logs(futures.part(0, episodes, problem))
    counts = as_chances(logs)
    fitted = fitted_problem(problem, counts)
    solver = Solver(fitted, 41)
    never, plan = solver.value(NEVER), solver.best_plan()[1]
    approximate, at_fit = approximate_bound(counts, problem, plan)
    ceiling = guaranteed_ceiling(confidence_box(logs, 0.04), problem)
    floor = plan_floor(futures, episodes, problem, 0.01)
    seeing = value_when_regime_is_seen(fitted, 41)
    return dict(
        ceiling=ceiling,
        floor=floor,
        guaranteed=100 * (ceiling - floor) / never,
        approximate=approximate,
        fitted=at_fit,
        hindsight=100 * (seeing - solver.value(plan)) / never,
        one_report=one_report(solver),
        uncertainty=uncertainty(fitted, fitted.high),
    )
