"""Simulated weeks, and the agents that decide when to buy a report.

Every agent keeps the exact belief about the regime and lets the same planner place the orders. Only the
buying of reports differs, so a difference in return is a difference in buying.
"""

import time

import lightgbm as lgb
import numpy as np

from stock.model import FIRST_STOCK, HIGHEST, LOWEST, STOCKS, WEEKS

NEVER = [0] * WEEKS


class Futures:
    """Regimes, demands and what each report would say, drawn once and shared by all agents."""

    def __init__(self, problem, count, seed, regime=None, demand=None):
        random = np.random.default_rng(seed)
        self.count, self.problem = count, problem
        if regime is None:
            regime = np.zeros((count, WEEKS), int)
            regime[:, 0] = random.random(count) < problem.high
            for t in range(1, WEEKS):
                u = random.random(count)
                regime[:, t] = np.where(regime[:, t - 1] == 1, u >= problem.fall, u < problem.rise)
            cumulative = problem.demand.cumsum(1)
            demand = (random.random((count, WEEKS))[..., None] > cumulative[regime][..., :-1]).sum(-1)
        self.regime, self.demand = regime, demand
        u = random.random((count, WEEKS, 1))
        self.answer = np.where(u < problem.accuracy, regime[..., None], 1 - regime[..., None])

    def repeated(self, times):
        copy = object.__new__(Futures)
        copy.problem, copy.count = self.problem, self.count * times
        for name in ("regime", "demand", "answer"):
            setattr(copy, name, np.concatenate([getattr(self, name)] * times))
        return copy

    def part(self, first, last, problem):
        """Episodes first to last, seen by an agent that believes in `problem`."""
        copy = object.__new__(Futures)
        copy.problem, copy.count = problem, last - first
        for name in ("regime", "demand", "answer"):
            setattr(copy, name, getattr(self, name)[first:last])
        return copy


class Shop:
    """Stock, belief and record of many copies of an agent.

    record: weeks since a report, its kind, its answer, the last four demands, a quick and a slow average.
    """

    def __init__(self, count, problem):
        self.stock = np.full(count, FIRST_STOCK)
        self.belief = np.full(count, problem.high)
        self.record = np.zeros((count, 9))
        self.record[:, 0] = 99.0
        self.record[:, 3:] = 4.0

    def repeated(self, times):
        copy = object.__new__(Shop)
        for name in ("stock", "belief", "record"):
            setattr(copy, name, np.concatenate([getattr(self, name)] * times))
        return copy

    def features(self, t):
        return np.c_[np.full(len(self.stock), t), self.stock, self.belief, self.record]


class Planner:
    """Order levels of an agent that buys reports by a given plan or, without one, in the best way."""

    def __init__(self, solver, plan):
        solver.value(plan, keep=True)
        self.report_value, self.grid = solver.report_value, solver.grid
        self.set_orders(solver.order_value)

    def set_orders(self, order_value):
        self.order_up_to = np.stack([best_stock_at_or_above(week) for week in order_value])

    def level(self, t, stock, belief):
        """Stock after ordering."""
        cell = np.rint(belief * (self.grid - 1)).astype(int)
        return self.order_up_to[t][stock - LOWEST, cell] + LOWEST

    def worth(self, t, stock, belief):
        """Value of no report, the cheap and the dear one: [choice, copy]."""
        position = belief * (self.grid - 1)
        cell = np.minimum(position.astype(int), self.grid - 2)
        weight, copy = position - cell, np.arange(len(stock))
        values = self.report_value[t][:, stock - LOWEST]
        return values[:, copy, cell] * (1 - weight) + values[:, copy, cell + 1] * weight


def best_stock_at_or_above(value):
    """For each stock level and belief: the best level that an order can reach."""
    choice = np.zeros(value.shape, int)
    choice[-1] = len(STOCKS) - 1
    best = value[-1].copy()
    for x in range(len(STOCKS) - 2, -1, -1):
        stay = value[x] >= best
        choice[x] = np.where(stay, x, choice[x + 1])
        best = np.maximum(best, value[x])
    return choice


def live_one_week(futures, shop, t, action, planner):
    """Buy the reports, order, meet the demand. Returns the income of the week."""
    problem = futures.problem
    i = np.where(action > 0)[0]
    k = action[i] - 1
    answer, accuracy, belief = futures.answer[i, t, k], problem.accuracy[k], shop.belief[i]
    high = belief * np.where(answer == 1, accuracy, 1 - accuracy)
    shop.belief[i] = high / (high + (1 - belief) * np.where(answer == 1, 1 - accuracy, accuracy))
    shop.record[:, 0] += 1
    shop.record[i, 0] = 0
    shop.record[i, 1] = action[i]
    shop.record[i, 2] = answer

    demand = futures.demand[:, t]
    left = planner.level(t, shop.stock, shop.belief) - demand
    income = demand - problem.holding * np.maximum(left, 0) - problem.shortage * np.maximum(-left, 0)
    income[i] -= problem.price[k]

    high = shop.belief * problem.demand[1, demand]
    after = high / (high + (1 - shop.belief) * problem.demand[0, demand])
    shop.belief = after * (1 - problem.fall) + (1 - after) * problem.rise
    shop.stock = np.clip(left, LOWEST, HIGHEST)
    shop.record[:, 4:7] = shop.record[:, 3:6]
    shop.record[:, 3] = demand
    shop.record[:, 7] += 0.3 * (demand - shop.record[:, 7])
    shop.record[:, 8] += 0.1 * (demand - shop.record[:, 8])
    return income


def play(futures, rule, planner, shop=None, first_week=0, first_action=None):
    """Total income of a rule. The first action can be set by hand, to try an option."""
    shop = Shop(futures.count, futures.problem) if shop is None else shop
    total = np.zeros(futures.count)
    for t in range(first_week, WEEKS):
        given = first_action is not None and t == first_week
        total += live_one_week(futures, shop, t, first_action if given else rule(shop, t), planner)
    return total


# ------------------------------------------------------------------ rules


def follow(plan):
    return lambda shop, t: np.full(len(shop.stock), plan[t])


def when_unsure(width, report):
    """Buy the report when the belief is within `width` of one half."""
    return lambda shop, t: np.where(np.abs(shop.belief - 0.5) < width, report, 0)


def exact_best(planner):
    """The best use of reports when the model is right."""
    return lambda shop, t: planner.worth(t, shop.stock, shop.belief).argmax(0)


def trained(models, caution=0.0):
    """Two pairs of models, each trained on half of the episodes. caution: subtract this many standard
    deviations between the two from what a report is worth."""

    def choose(shop, t):
        features = shop.features(t)
        worth = np.array([[m.predict(features, num_threads=1) for m in half] for half in models])
        score = worth.mean(0) - caution * worth.std(0)
        return np.where(score.max(0) > 0, score.argmax(0) + 1, 0)

    return choose


# ------------------------------------------------------------------ training


def train(problem, planner, count, seed, rounds=2):
    """Learns what each report adds. Every option is tried from the same state on the same future. In the
    second round the first selector acts afterwards."""
    rule, found = follow(NEVER), []
    for part in range(rounds):
        futures = Futures(problem, count, seed + 10 * part)
        branches = futures.repeated(3)
        random = np.random.default_rng(seed + 10 * part + 1)
        shop = Shop(count, problem)
        option = np.repeat([0, 1, 2], count)
        wander = random.random(count) < 0.5
        inputs, targets, halves = [], [], []
        for t in range(WEEKS):
            inputs.append(shop.features(t))
            value = play(branches, rule, planner, shop.repeated(3), t, option).reshape(3, count)
            targets.append((value[1:] - value[0]).T)
            halves.append(np.arange(count) % 2)
            anything = np.where(random.random(count) < 0.6, 0, random.integers(1, 3, count))
            live_one_week(futures, shop, t, np.where(wander, anything, rule(shop, t)), planner)
        inputs, targets, halves = map(np.concatenate, (inputs, targets, halves))
        settings = dict(
            objective="regression",
            num_leaves=8,
            learning_rate=0.1,
            min_data_in_leaf=200,
            lambda_l2=5.0,
            num_threads=1,
            verbosity=-1,
            seed=seed % 1000,
        )
        models = [
            [
                lgb.train(settings, lgb.Dataset(inputs[halves == h], targets[halves == h][:, k]), 50)
                for k in (0, 1)
            ]
            for h in (0, 1)
        ]
        rule = trained(models)
        found.append(models)
    return found


def tuned_selector(problem, planner, seed):
    """Train, then choose round and caution on 4,000 other episodes; the simple rule `when_unsure` is tuned on
    the same ones. The selector pays for its own computing time, at the price of one cheap report a second;
    this time is measured, so gains differ by about 0.001 points from run to run."""
    models = train(problem, planner, 1500, seed)
    validation = Futures(problem, 4000, seed + 500)
    choices = [(part, caution) for part in (0, 1) for caution in (0.0, 1.0)]
    part, caution = max(choices, key=lambda c: play(validation, trained(models[c[0]], c[1]), planner).mean())
    widths = [(0.05 * i, report) for report in (1, 2) for i in range(1, 10)]
    simple = max(widths, key=lambda c: play(validation, when_unsure(*c), planner).mean())
    selector, one = trained(models[part], caution), Shop(1, problem)
    started = time.perf_counter()
    for _ in range(50):
        selector(one, 0)
    computing = WEEKS * problem.price[0] * (time.perf_counter() - started) / 50
    return selector, computing, when_unsure(*simple)
