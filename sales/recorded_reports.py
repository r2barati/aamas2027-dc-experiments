"""Recorded sales and recorded reports: nothing is simulated.

Before an order the agent may pay to learn whether the same product sold well last week in the other
states (report 1), or whether a trained forecaster expects high sales this week (report 2). How well each
report tells the regime is estimated from the weeks before. The model takes every error of a report as
new, but real errors last for weeks. The selector learns how much the model misjudges a report.
"""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from sales.demand_model import chance_of_high, fit, in_lots
from sales.simulated_reports import COSTS, HALF
from stock.agents import NEVER, Planner
from stock.model import (
    DEMANDS,
    FIRST_STOCK,
    HIGHEST,
    LOWEST,
    WEEKS,
    Solver,
    make_problem,
)

STRETCHES = (177, 197, 217, 237, 257)  # weeks recorded before each stretch of the test
TRAINING = (137, 157, 177, 197, 217, 237)  # the same for the products that the selector learns from
PRICES = (0.02, 0.04)
FEATURES = (
    "week, stock, belief, worth of report 1 and 2 in the model, belief x (1 - belief), "
    "chance that report 1 says high in the low and high regime, the same for report 2, "
    "switching rates up and down, average demand in the low and high regime, last sales, last four, "
    "weeks since report 1 and 2, their last answers, how wrong they turned out, "
    "recent errors of report 1 and 2, how often an error of report 1 and 2 followed an error, the plan"
)


@dataclass
class Series:
    """One product with everything that is recorded about it."""

    number: int
    item: int
    weekly: np.ndarray
    others: np.ndarray  # weekly sales in the other states
    forecast: np.ndarray


def load_series(sales, forecast, chosen, step=1):
    result = []
    for number in range(0, len(chosen), step):
        s = chosen[number]
        own = sales.weekly[s]
        level = [own[0]] + [own[max(t - 52, 0) : t].mean() for t in range(1, len(own))]
        result.append(
            Series(number, int(sales.item[s]), own, sales.weekly[sales.other_states(s)], forecast[s] * level)
        )
    return result


# ------------------------------------------------------------------ what the reports say, and how good they are


def report_histories(series, week, high):
    """For both reports: the recorded signal, its delay, the signal in the last two years, and the chance of
    the high regime in the same weeks."""
    first = max(week - 104, 117)
    high = high[-(week - first) :]
    scale = np.maximum(series.others[:, week - 52 : week].mean(1), 1e-9)
    signals = (((series.others / scale[:, None]).mean(0), 1), (series.forecast, 0))
    return [(signal, delay, signal[first - delay : week - delay], high) for signal, delay in signals]


def says_high_rates(past, limit, high):
    """How often the report says "high" in the high and in the low regime, if that means: above `limit`."""
    says = past > limit
    in_high = ((says * high).sum() + 1) / (high.sum() + 2)
    in_low = ((says * (1 - high)).sum() + 1) / ((1 - high).sum() + 2)
    return in_high, in_low


def reports_for_stretch(series, week, high):
    """The reports of the next 20 weeks, and [report][regime]: the chance that a report says "high". The
    limit that separates the regimes best is used; the rates are pulled half way to their middle."""
    answers, rates = [], []
    for signal, delay, past, chance in report_histories(series, week, high):
        limits = np.quantile(past, np.linspace(0.1, 0.9, 17))
        found = [(*says_high_rates(past, limit, chance), limit) for limit in limits]
        in_high, in_low, limit = max(found, key=lambda f: f[0] - f[1])
        middle = (in_high + in_low) / 2
        answers.append(signal[week - delay : week + WEEKS - delay] > limit)
        rates.append((middle + 0.5 * (in_low - middle), middle + 0.5 * (in_high - middle)))
    return np.array(answers).T, np.clip(rates, 0.02, 0.98)


def past_errors(series, week, high):
    """For both reports: how far each past answer was from the regime."""
    errors = []
    for _, _, past, chance in report_histories(series, week, high):
        found = []
        for limit in np.quantile(past, np.linspace(0.1, 0.9, 17)):
            in_high, in_low = says_high_rates(past, limit, chance)
            found.append((in_high - in_low, limit))
        errors.append(np.abs((past > max(found)[1]) - chance))
    return errors


def after_an_error(error):
    """How often an error followed an error."""
    return ((error[1:] * error[:-1]).sum() + 0.3) / (error[:-1].sum() + 1)


class ReportSolver(Solver):
    """As Solver, but a report has its own chance of saying "high" in each regime."""

    def __init__(self, problem, rates, grid=51):
        self.rates = rates
        super().__init__(problem, grid)

    def report_answers(self):
        b, found = self.belief, []
        for in_low, in_high in self.rates:
            for says_high in (0, 1):
                if_high = in_high if says_high else 1 - in_high
                if_low = in_low if says_high else 1 - in_low
                chance = b * if_high + (1 - b) * if_low
                found.append((chance, *self.place(b * if_high / chance)))
        return found


class Stretch:
    """One product in one stretch of 20 weeks: the model known beforehand, and what then happened."""

    def __init__(self, series, week, model):
        self.series, self.week = series, week
        lots = in_lots(series.weekly, week)
        high = chance_of_high(lots[week - 104 : week], model)
        self.answers, self.rates = reports_for_stretch(series, week, high)
        self.problem = make_problem(model, *COSTS, PRICES)
        solver = ReportSolver(self.problem, self.rates)
        self.never, self.best = solver.value(NEVER), solver.value()
        self.plan_value, self.plan = solver.best_of((NEVER, [2] * WEEKS, HALF, [0, 2] * 10))
        self.planner, self.orders = Planner(solver, None), Planner(solver, NEVER)
        self.demand, self.history = lots[week : week + WEEKS], lots[week - 4 : week]
        self.unit = 100 / self.never
        self.mean = self.problem.demand @ np.arange(DEMANDS)
        self.errors = past_errors(series, week, high)
        recent = [(error[-8:].mean(), after_an_error(error)) for error in self.errors]
        self.constant = np.r_[self.rates.ravel(), model["rise"], model["fall"], self.mean]
        self.recent = np.array(recent).T.ravel()


# ------------------------------------------------------------------ agents that follow the model's belief


class Agents:
    """Copies of the agent in one stretch, each with its own stock, belief, return and record."""

    own = ("stock", "belief", "earned", "since", "last", "wrong")

    def __init__(self, stretch, planner, count):
        self.stretch, self.planner = stretch, planner
        self.stock = np.full(count, FIRST_STOCK)
        self.belief = np.full(count, float(stretch.problem.high))
        self.earned = np.zeros(count)
        self.since = np.full((count, 2), 20.0)  # weeks since each report
        self.last = np.zeros((count, 2))  # its answer: 1 high, -1 low
        self.wrong = np.zeros((count, 2))  # how wrong it turned out

    def copies(self, which):
        copy = object.__new__(Agents)
        copy.stretch, copy.planner = self.stretch, self.planner
        for name in self.own:
            setattr(copy, name, getattr(self, name)[which].copy())
        return copy

    def model_worth(self, t):
        """What each report adds now, in the model: [copy, report]."""
        value = self.planner.worth(t, self.stock, self.belief)
        return (value[1:] - value[0]).T

    def features(self, t):
        """See FEATURES. The worth is in percent of the return without reports."""
        s, one = self.stretch, np.ones(len(self.stock))
        sold = np.r_[s.history, s.demand[:t]]
        return np.c_[
            one * t,
            self.stock,
            self.belief,
            self.model_worth(t) * s.unit,
            self.belief * (1 - self.belief),
            one[:, None] * s.constant,
            one * sold[-1],
            one * sold[-4:].mean(),
            self.since,
            self.last,
            self.wrong,
            one[:, None] * s.recent,
            one * s.plan[t],
        ]

    def step(self, t, action):
        """Buy the reports, order, meet the recorded demand."""
        s, p, demand = self.stretch, self.stretch.problem, self.stretch.demand[t]
        self.since += 1
        for k in (0, 1):
            i = action == k + 1
            if i.any():
                in_low, in_high = s.rates[k] if s.answers[t][k] else 1 - s.rates[k]
                belief = self.belief[i]
                self.belief[i] = belief * in_high / (belief * in_high + (1 - belief) * in_low)
                self.earned[i] -= p.price[k]
                self.since[i, k] = 0
                self.last[i, k] = 1 if s.answers[t][k] else -1
        left = self.planner.level(t, self.stock, self.belief) - demand
        self.earned += demand - p.holding * np.maximum(left, 0) - p.shortage * np.maximum(-left, 0)
        high = self.belief * p.demand[1, demand]
        after = high / (high + (1 - self.belief) * p.demand[0, demand])
        turned_out = np.where(self.last > 0, 1 - after[:, None], after[:, None])
        self.wrong = np.where(self.since == 0, turned_out, self.wrong)
        self.belief = after * (1 - p.fall) + (1 - after) * p.rise
        self.stock = np.clip(left, LOWEST, HIGHEST).astype(int)


def best_action(worth):
    return np.where(worth.max(1) > 0, worth.argmax(1) + 1, 0)


def earned_by(stretch, planner, rule):
    """Return of one agent in percent, and the number of reports it bought."""
    agent, bought = Agents(stretch, planner, 1), 0
    for t in range(WEEKS):
        action = rule(agent, t)
        agent.step(t, action)
        bought += int(action[0] > 0)
    return float(stretch.unit * agent.earned[0]), bought


# ------------------------------------------------------------------ the selector


def try_options(job, copies=4):
    """Training data from one stretch. Demand and reports do not react to the agent, so on past weeks every
    option can be tried from the same state, with what then really happened."""
    stretch = Stretch(*job)
    random = np.random.default_rng([stretch.series.number, stretch.week, 7])
    agents = Agents(stretch, stretch.planner, copies)
    inputs, gains = [], []
    for t in range(WEEKS):
        inputs.append(agents.features(t))
        branches = agents.copies(np.tile(np.arange(copies), 3))
        branches.earned[:] = 0
        branches.step(t, np.repeat([0, 1, 2], copies))
        for later in range(t + 1, WEEKS):
            branches.step(later, best_action(branches.model_worth(later)))
        value = branches.earned.reshape(3, copies) * stretch.unit
        gains.append((value[1:] - value[0]).T)
        usual = best_action(agents.model_worth(t))
        wander = (np.arange(copies) > 0) & (random.random(copies) < 0.4)
        agents.step(t, np.where(wander, random.integers(0, 3, copies), usual))
    size = np.full(copies * WEEKS, stretch.never)
    inputs, gains = [np.concatenate(x).astype(np.float32) for x in (inputs, gains)]
    return stretch.week, inputs, gains, size


def learn_correction(inputs, gains, size):
    """Learns what a report was worth minus what the model said, one small model for each report."""
    settings = dict(
        objective="regression",
        learning_rate=0.05,
        lambda_l2=50.0,
        feature_fraction=0.7,
        bagging_fraction=0.5,
        bagging_freq=1,
        num_threads=1,
        verbosity=-1,
        seed=1,
        num_leaves=4,
        min_data_in_leaf=4000,
    )
    missing = gains - inputs[:, 3:5]
    return [lgb.train(settings, lgb.Dataset(inputs, missing[:, k], weight=size), 60) for k in (0, 1)]


def same_correction(inputs, gains, size):
    """The control: one number for each report, the same in every state."""
    return np.average(gains - inputs[:, 3:5], weights=size, axis=0)


def train_all(data):
    """For each stretch of the test: the learned and the constant correction, from stretches that ended before
    it starts."""
    found = {}
    for week in STRETCHES:
        known = [part for part in data if part[0] <= week - WEEKS]
        inputs, gains, size = (np.concatenate([part[q] for part in known]).astype(float) for q in (1, 2, 3))
        found[week] = learn_correction(inputs, gains, size), same_correction(inputs, gains, size)
    return found


# ------------------------------------------------------------------ a planner that is told that errors last


class LastingErrors:
    """Keeps a joint belief over the regime and over "this report is wrong now" for both reports. How often
    errors occur and how long they last is estimated from the two years before. A report is valued by what it
    says given all this; later reports are not planned for."""

    def __init__(self, stretch):
        self.stretch, p = stretch, stretch.problem
        self.stock, self.earned = FIRST_STOCK, 0.0
        self.error_moves, now = [], []
        for error in stretch.errors:
            overall = float(np.clip(0.5 + 0.5 * (error.mean() - 0.5), 0.02, 0.6))  # half way to one half
            lasting = float(np.clip(after_an_error(error), overall, 0.97))
            begins = min(overall * (1 - lasting) / (1 - overall), 1.0)
            self.error_moves.append(np.array([[1 - begins, begins], [1 - lasting, lasting]]))
            now.append(np.array([1 - error[-1], error[-1]]) @ self.error_moves[-1])
        high = float(p.high)
        self.joint = np.einsum("s,a,b->sab", [1 - high, high], *now)
        self.moves = np.array([[1 - p.rise, p.rise], [p.fall, 1 - p.fall]])
        regime, first, second = np.indices((2, 2, 2))
        self.says_high = [(regime ^ first) == 1, (regime ^ second) == 1]

    def value(self, t, belief):
        planner = self.stretch.planner
        position = belief * (planner.grid - 1)
        cell = min(int(position), planner.grid - 2)
        values, weight = planner.report_value[t, 0, self.stock - LOWEST], position - cell
        return values[cell] * (1 - weight) + values[cell + 1] * weight

    def choose(self, t):
        now = self.value(t, self.joint[1].sum())
        best = (0, 0)
        for k in (0, 1):
            worth = -self.stretch.problem.price[k] - now
            for answer in (self.says_high[k], ~self.says_high[k]):
                after = self.joint * answer
                chance = after.sum()
                if chance > 1e-12:
                    worth += chance * self.value(t, after[1].sum() / chance)
            best = max(best, (worth, k + 1))
        return best[1]

    def step(self, t, action):
        s, p, demand = self.stretch, self.stretch.problem, int(self.stretch.demand[t])
        if action:
            agrees = self.says_high[action - 1] == bool(s.answers[t][action - 1])
            self.joint = self.joint * agrees + 1e-15
            self.joint /= self.joint.sum()
            self.earned -= p.price[action - 1]
        level = s.planner.level(t, np.array([self.stock]), np.array([self.joint[1].sum()]))
        left = int(level[0]) - demand
        self.earned += demand - p.holding * max(left, 0) - p.shortage * max(-left, 0)
        after = self.joint * p.demand[:, demand][:, None, None]
        after /= after.sum()
        self.joint = np.einsum("sab,sx,ay,bz->xyz", after, self.moves, *self.error_moves)
        self.stock = min(max(left, LOWEST), HIGHEST)

    def play(self):
        bought = 0
        for t in range(WEEKS):
            action = self.choose(t)
            bought += action > 0
            self.step(t, action)
        return float(self.stretch.unit * self.earned), int(bought)


# ------------------------------------------------------------------ the test


def compare(job):
    """All agents on the same recorded weeks. Returns are in percent of the expected return without reports."""
    series, week, model, (learned, constant) = job
    stretch = Stretch(series, week, model)

    def corrected(agents, t):
        features = agents.features(t)
        correction = np.array([m.predict(features, num_threads=1) for m in learned]).T
        return best_action(features[:, 3:5] + correction)

    results = dict(
        never=earned_by(stretch, stretch.orders, lambda agents, t: np.zeros(1, int)),
        plan=earned_by(stretch, stretch.orders, lambda agents, t: np.full(1, stretch.plan[t])),
        planner=earned_by(stretch, stretch.planner, lambda agents, t: best_action(agents.model_worth(t))),
        learned=earned_by(stretch, stretch.planner, corrected),
        constant=earned_by(
            stretch, stretch.planner, lambda agents, t: best_action(agents.features(t)[:, 3:5] + constant)
        ),
        lasting=LastingErrors(stretch).play(),
    )
    row = dict(
        product=series.number,
        item=series.item,
        weeks_before=week,
        without_reports=stretch.never,
        headroom=stretch.unit * (stretch.best - stretch.plan_value),
    )
    for name, (value, _) in results.items():
        row[f"return_{name}"] = value
    for name, (_, bought) in results.items():
        row[f"reports_{name}"] = bought
    return row


def jobs(all_series, stretches):
    result = []
    for week in stretches:
        models = fit(np.stack([in_lots(s.weekly, week)[week - 104 : week] for s in all_series]))
        result += [(series, week, model) for series, model in zip(all_series, models)]
    return result
