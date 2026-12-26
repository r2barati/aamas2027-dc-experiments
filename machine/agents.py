"""Simulated machines, and the agents that decide when to inspect.

Every agent keeps the exact belief that the machine is worn. Only the buying of inspections and, with it,
the rule for running or repairing differ.
"""

import lightgbm as lgb
import numpy as np

from machine.model import STEPS, read

NEVER = [0] * STEPS


class Chances:
    """Random numbers shared by all agents: wear, breakdown, output, and the two inspections."""

    def __init__(self, count, seed):
        self.count, self.u = count, np.random.default_rng(seed).random((count, STEPS, 5))

    def repeated(self, times):
        copy = object.__new__(Chances)
        copy.count, copy.u = self.count * times, np.concatenate([self.u] * times)
        return copy


class Machines:
    """True state, belief and record of many machines.

    record: steps since new, steps since an inspection, its answer, the last three outputs."""

    def __init__(self, count, problem):
        self.worn = np.zeros(count, int)
        self.belief = np.full(count, problem.wear)
        self.record = np.zeros((count, 6))
        self.record[:, 1] = 50
        self.record[:, 3:] = 1.5
        self.is_new = np.ones(count, bool)

    def repeated(self, times):
        copy = object.__new__(Machines)
        for name in ("worn", "belief", "record", "is_new"):
            setattr(copy, name, np.concatenate([getattr(self, name)] * times))
        return copy

    def features(self, t):
        return np.c_[np.full(len(self.belief), t), self.belief, self.record]


def one_step(chances, machines, t, action, solver):
    """Inspect, run or repair, and learn from what is seen. Returns the income."""
    p, m, u = solver.problem, machines, chances.u[:, t]
    m.worn = np.where(m.is_new, 0, m.worn)
    m.worn = np.where((m.worn == 0) & (u[:, 0] < p.wear), 1, m.worn)
    income = np.zeros(len(m.belief))
    m.record[:, 1] += 1
    i = np.where(action > 0)[0]
    if len(i):
        k = action[i] - 1
        accuracy, belief = p.accuracy[k], m.belief[i]
        answer = np.where(u[i, 3 + k] < accuracy, m.worn[i], 1 - m.worn[i])
        worn = belief * np.where(answer == 1, accuracy, 1 - accuracy)
        m.belief[i] = worn / (worn + (1 - belief) * np.where(answer == 1, 1 - accuracy, accuracy))
        income[i] -= p.price[k]
        m.record[i, 1] = 0
        m.record[i, 2] = answer * (1 + k)

    run = read(solver.run_advantage[t], m.belief) >= 0
    breaks = run & (m.worn == 1) & (u[:, 1] < p.fail)
    output = (u[:, 2, None] > p.chance.cumsum(1)[m.worn][:, :-1]).sum(1)
    goes_on = run & ~breaks
    income += np.where(goes_on, p.output[output], 0) - p.breakdown_cost * breaks - p.repair_cost * ~run

    worn = m.belief * (1 - p.fail) * p.chance[1, output]
    after = worn / (worn + (1 - m.belief) * p.chance[0, output])
    m.belief = np.where(goes_on, after + (1 - after) * p.wear, p.wear)
    m.is_new = ~goes_on
    m.record[:, 0] = np.where(goes_on, m.record[:, 0] + 1, 0)
    m.record[:, 4:] = m.record[:, 3:5]
    m.record[:, 3] = np.where(goes_on, output, -1)
    return income


def play(chances, rule, solver, machines=None, first_step=0, first_action=None):
    """Total income of a rule. The first action can be set by hand, to try an option."""
    machines = Machines(chances.count, solver.problem) if machines is None else machines
    total = np.zeros(chances.count)
    for t in range(first_step, STEPS):
        given = first_action is not None and t == first_step
        total += one_step(chances, machines, t, first_action if given else rule(machines, t), solver)
    return total


def follow(plan):
    return lambda machines, t: np.full(len(machines.belief), plan[t])


def exact_best(solver):
    return lambda machines, t: read(solver.option_value[t], machines.belief).argmax(0)


def between(low, width, inspection):
    """Simple rule: inspect when the belief lies in a fixed range."""
    return lambda machines, t: np.where(
        (machines.belief > low) & (machines.belief < low + width), inspection, 0
    )


SIMPLE_RULES = [
    (low, width, inspection)
    for inspection in (1, 2)
    for low in (0.05, 0.1, 0.2, 0.3, 0.4)
    for width in (0.1, 0.2, 0.3, 0.5)
]


def trained(models, caution=0.0):
    """Two pairs of models, each trained on half of the episodes. caution: subtract this many standard
    deviations between the two from what an inspection is worth."""

    def choose(machines, t):
        features = machines.features(t)
        worth = np.array([[m.predict(features, num_threads=1) for m in half] for half in models])
        score = worth.mean(0) - caution * worth.std(0)
        return np.where(score.max(0) > 0, score.argmax(0) + 1, 0)

    return choose


def train(solver, count, seed, rounds, trees, add_up):
    """Learns what each inspection adds, by trying every option from the same state with the same random
    numbers. From the second round on, the selector of the round before acts afterwards. add_up: from the
    third round on, keep the data of the rounds before and follow the selector more often."""
    rule, found, kept = follow(NEVER), [], []
    for part in range(rounds):
        chances = Chances(count, seed + 10 * part)
        branches = chances.repeated(3)
        random = np.random.default_rng(seed + 10 * part + 1)
        machines = Machines(count, solver.problem)
        option = np.repeat([0, 1, 2], count)
        wander = random.random(count) < (0.3 if add_up and part else 0.5)
        inputs, targets, halves = [], [], []
        for t in range(STEPS):
            inputs.append(machines.features(t))
            value = play(branches, rule, solver, machines.repeated(3), t, option).reshape(3, count)
            targets.append((value[1:] - value[0]).T)
            halves.append(np.arange(count) % 2)
            anything = np.where(random.random(count) < 0.6, 0, random.integers(1, 3, count))
            one_step(chances, machines, t, np.where(wander, anything, rule(machines, t)), solver)
        new = tuple(map(np.concatenate, (inputs, targets, halves)))
        kept = (kept if add_up and part > 1 else []) + [new]
        x, y, half = (np.concatenate([data[q] for data in kept]) for q in range(3))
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
            [lgb.train(settings, lgb.Dataset(x[half == h], y[half == h][:, k]), trees) for k in (0, 1)]
            for h in (0, 1)
        ]
        rule = trained(models)
        found.append(models)
    return found


def tuned(solver, models, validation):
    """The round and caution that earn most on other episodes."""
    choices = [(part, caution) for part in range(len(models)) for caution in (0.0, 1.0)]
    part, caution = max(choices, key=lambda c: play(validation, trained(models[c[0]], c[1]), solver).mean())
    return trained(models[part], caution)
