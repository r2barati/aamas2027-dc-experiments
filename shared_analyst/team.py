"""Many agents, one analyst who can write only a few reports a week.

Each agent runs its own product (stock/model.py) and sees only its own sales and reports. The best joint
agent would have to follow all stocks and beliefs at once, which is out of reach. The ceiling is not: a
charge on each report separates the agents, so each can be solved alone.
"""

import numpy as np
from scipy.optimize import minimize

from stock.agents import Planner, Shop, best_stock_at_or_above, live_one_week
from stock.model import LIBRARY, LOWEST, STOCKS, WEEKS, Solver, as_doubles

NEVER = [0] * WEEKS


class Team:
    """Exact ceiling and best joint plan for several products and `reports` reports a week."""

    def __init__(self, problems, reports, grid=31):
        self.problems, self.reports, self.grid = problems, reports, grid
        self.solvers = [Solver(problem, grid) for problem in problems]
        for solver in self.solvers:
            solver.prepare()
        self.report_value = [np.zeros((WEEKS, 3, len(STOCKS), grid)) for _ in problems]
        self.order_value = [np.zeros((WEEKS, len(STOCKS), grid)) for _ in problems]
        self.never = sum(solver.value(NEVER) for solver in self.solvers)
        found = minimize(
            self.value_and_slope,
            np.full(WEEKS, 0.3),
            jac=True,
            bounds=[(0, None)] * WEEKS,
            method="L-BFGS-B",
            options=dict(maxiter=60),
        )
        self.charges = found.x
        self.ceiling = self.value_and_slope(found.x)[0]  # valid for any charges

    def value_and_slope(self, charges):
        """All charges for the reports on offer, plus what each agent earns alone at these charges."""
        charges, bought = np.ascontiguousarray(charges, float), np.zeros(WEEKS)
        total, slope = self.reports * charges.sum(), np.full(WEEKS, float(self.reports))
        for solver, reports, orders in zip(self.solvers, self.report_value, self.order_value):
            total += LIBRARY.charged(
                solver.c_model,
                WEEKS,
                as_doubles(charges),
                *solver.start,
                as_doubles(reports),
                as_doubles(orders),
                as_doubles(bought),
            )
            slope -= bought
        return total, slope

    def best_plan(self):
        """Who gets a report in which week, all fixed in advance: add the best report until none helps, then
        try to give each one to another agent. Returns its value and plan[agent, week]."""
        agents = len(self.solvers)
        plan = np.zeros((agents, WEEKS), int)
        value = np.array([solver.value(NEVER) for solver in self.solvers])
        gain = np.full((agents, WEEKS, 3), -np.inf)

        def renew(j):
            for t in range(WEEKS):
                for choice in range(3):
                    if choice == plan[j, t]:
                        gain[j, t, choice] = -np.inf
                        continue
                    changed = plan[j].copy()
                    changed[t] = choice
                    gain[j, t, choice] = self.solvers[j].value(changed) - value[j]

        def put(j, t, choice):
            value[j] += gain[j, t, choice]
            plan[j, t] = choice
            renew(j)

        for j in range(agents):
            renew(j)
        while True:
            full = (plan > 0).sum(0) >= self.reports
            allowed = gain.copy()
            allowed[:, full, 1:] = np.where((plan[:, full] > 0)[..., None], gain[:, full, 1:], -np.inf)
            j, t, choice = np.unravel_index(allowed.argmax(), allowed.shape)
            if allowed[j, t, choice] > 1e-7:
                put(j, t, choice)
                continue
            best, move = 1e-7, None
            for t in np.where(full)[0]:
                for giver in np.where(plan[:, t] > 0)[0]:
                    for taker in np.where(plan[:, t] == 0)[0]:
                        total = gain[giver, t, 0] + gain[taker, t, 1:].max()
                        if total > best:
                            best, move = total, (giver, taker, t, int(gain[taker, t, 1:].argmax()) + 1)
            if move is None:
                return value.sum(), plan
            giver, taker, t, choice = move
            put(giver, t, 0)
            put(taker, t, choice)


class Orders:
    """Order levels of an agent that will buy reports at the charges of the ceiling."""

    def __init__(self, order_value, grid):
        self.grid = grid
        self.order_up_to = np.stack([best_stock_at_or_above(week) for week in order_value])

    level = Planner.level


def simulate(team, futures, choose, orders):
    """Total income. futures: one set per agent. choose(week, shops) -> report for each [agent, episode]."""
    count = futures[0].count
    shops, total = [Shop(count, problem) for problem in team.problems], np.zeros(count)
    for t in range(WEEKS):
        action = choose(t, shops)
        assert ((action > 0).sum(0) <= team.reports).all()
        for future, shop, given, order in zip(futures, shops, action, orders):
            total += live_one_week(future, shop, t, given, order)
    return total


# ------------------------------------------------------------------ who gets the reports


def worth(report_value, shop, t, grid):
    """What the better report adds for one agent now, after its price; and which report that is."""
    position = shop.belief * (grid - 1)
    cell = np.minimum(position.astype(int), grid - 2)
    weight, copy = position - cell, np.arange(len(shop.stock))
    values = report_value[t][:, shop.stock - LOWEST]
    values = values[:, copy, cell] * (1 - weight) + values[:, copy, cell + 1] * weight
    added = values[1:] - values[0]
    return added.max(0), added.argmax(0) + 1


def all_worths(report_values, shops, t, grid):
    pairs = [worth(values, shop, t, grid) for values, shop in zip(report_values, shops)]
    return map(np.array, zip(*pairs))


def to_the_highest(worths, reports, limit):
    """Reports go to the agents with the largest positive worth."""
    chosen = np.argsort(-worths, 0)[:limit]
    action = np.zeros(worths.shape, int)
    np.put_along_axis(action, chosen, np.take_along_axis(np.where(worths > 0, reports, 0), chosen, 0), 0)
    return action


def coordinator(team):
    """Knows every stock and belief, and gives the reports to the agents they help most."""

    def choose(t, shops):
        added, report = all_worths(team.report_value, shops, t, team.grid)
        return to_the_highest(added + team.charges[t], report, team.reports)

    return choose


def ask_if_worth_it(report_values, team, random):
    """Each agent asks if the report is worth more to it than it costs; if too many ask, lots decide. The
    costs are in the values: with the charges of the ceiling ("prices"), or without them ("selfish")."""

    def choose(t, shops):
        added, report = all_worths(report_values, shops, t, team.grid)
        lots = np.where(added > 0, random.random(added.shape) + 1e-9, 0)
        return to_the_highest(lots, report, team.reports)

    return choose


def take_turns(report_values, team):
    """The analyst goes round the agents; whoever's turn it is may decline."""

    def choose(t, shops):
        agents = len(shops)
        added, report = all_worths(report_values, shops, t, team.grid)
        turn = np.isin(np.arange(agents), [(t * team.reports + i) % agents for i in range(team.reports)])
        return np.where(turn[:, None] & (added > 0), report, 0)

    return choose
