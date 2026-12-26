"""Recorded sales, simulated reports. The demand is what really sold; only the reports come from the model.

The model is fitted again before each stretch of 20 weeks, to the two years before it. The planner that is
best in this model is then compared with the best plan on the recorded weeks.
"""

import numpy as np

from sales.demand_model import chance_of_high, draw_regimes, fit, in_lots
from stock.agents import NEVER, Futures, Planner, exact_best, follow, play
from stock.model import WEEKS, Solver, make_problem

STRETCHES = (197, 217, 237, 257)  # weeks recorded before each stretch
COSTS, PRICES = (0.5, 2.0), (0.05, 0.15)
HALF = [1, 0] * 10


def replay(futures, best, orders_best, plan, orders):
    """Average income of the planner, of the best plan, and without reports."""
    return [
        play(futures, best, orders_best),
        play(futures, follow(plan), orders),
        play(futures, follow(NEVER), orders),
    ]


def one_product(job):
    weekly, number, models = job
    rows, plan = [], None
    for q, week in enumerate(STRETCHES):
        lots = in_lots(weekly, week)
        problem = make_problem(models[q], *COSTS, PRICES)
        solver = Solver(problem, 51)
        never, best = solver.value(NEVER), solver.value()
        starts = (NEVER, [1] * WEEKS, HALF) if plan is None else (plan, HALF)
        plan_value, plan = solver.best_of(starts)
        planner, orders = Planner(solver, None), Planner(solver, NEVER)
        regimes = draw_regimes(lots, models[q], 60, np.random.default_rng([number, q, 5]))
        stretch = slice(week, week + WEEKS)
        futures = Futures(
            problem, 60, 910_000_000 + 100 * number + q, regimes[:, stretch], np.tile(lots[stretch], (60, 1))
        )
        by_planner, by_plan, without = replay(futures, exact_best(planner), planner, plan, orders)
        unit = 100 / never
        rows.append(
            dict(
                weeks_before=week,
                without_reports=never,
                headroom=unit * (best - plan_value),
                plan=unit * (plan_value - never),
                gain=float(unit * (by_planner - by_plan).mean()),
                gain_of_plan=float(unit * (by_plan - without).mean()),
            )
        )
    return rows


def jobs(sales, count=None):
    series, numbers = sales.simulated_reports()
    series, numbers = series[:count], numbers[:count]
    fits = [fit(np.stack([in_lots(sales.weekly[s], w)[w - 104 : w] for s in series])) for w in STRETCHES]
    return series, [
        (sales.weekly[s], n, [f[i] for f in fits]) for i, (s, n) in enumerate(zip(series, numbers))
    ]


# ------------------------------------------------------------------ the first forecast, which failed


def first_forecast(job):
    """Fitted once, to weeks 1 to 197, and not again. All four stretches at once."""
    weekly, number = job
    known = STRETCHES[0]
    lots = np.minimum(np.rint(weekly / (weekly[:known].mean() / 4)), 10).astype(int)
    model = fit(lots[None, :known])[0]
    problem = make_problem(model, *COSTS, PRICES)
    solver = Solver(problem)
    never, best = solver.value(NEVER), solver.value()
    plan_value, plan = solver.best_plan()
    orders, planner = Planner(solver, NEVER), Planner(solver, None)
    regime = (chance_of_high(lots, model) > 0.5).astype(int)
    regimes, demands = [
        np.concatenate([np.tile(x[w : w + WEEKS], (50, 1)) for w in STRETCHES]) for x in (regime, lots)
    ]
    futures = Futures(problem, 200, 900_000_000 + number, regimes, demands)
    by_planner, by_plan, _ = replay(futures, exact_best(planner), planner, plan, orders)
    return dict(
        without_reports=never,
        headroom=100 * (best / never - 1) - 100 * (plan_value / never - 1),
        gain=100 * float(by_planner.mean() - by_plan.mean()) / never,
    )
