"""Tools of hidden, changing quality.

A problem has K tools and 20 steps. Each tool is good or bad, and its quality may switch between
steps. At each step the agent may use one tool, or none. A use shows a reading (one of 9 levels)
and pays a reward that the reading fixes; the price of the use is already taken off. The agent sees
only the readings it bought.

Shapes: quality and reading are [episode, step, tool]; quality is 0 (bad) or 1 (good).
Actions: 0 = no tool, k = tool number k (counted from 1).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

STEPS = 20
LEVELS = 9
PROBLEM_FILE = Path(__file__).parents[1] / "data" / "tool_problems.json"


@dataclass
class ToolProblem:
    chance: np.ndarray  # [tool, quality, reading]: chance of each reading
    reward: np.ndarray  # [tool, reading]: reward of each reading, net of the price
    switch: np.ndarray  # [tool]: chance that the quality changes between two steps
    start: np.ndarray  # [tool]: chance of being good at the first step
    mean: np.ndarray = field(init=False)  # [tool, quality]: average reward

    def __post_init__(self):
        self.mean = np.einsum("khy,ky->kh", self.chance, self.reward)

    @property
    def tools(self):
        return len(self.reward)


def load_problems(test):
    """The problems of one test, in order. See data/README.md for how they were drawn."""
    with open(PROBLEM_FILE) as file:
        stored = json.load(file)[test]
    return [ToolProblem(**{name: np.array(value) for name, value in p.items()}) for p in stored]


# ------------------------------------------------------------------ belief: the chance of being good


def after_switch(belief, rate):
    return belief * (1 - rate) + (1 - belief) * rate


def after_reading(belief, tool, reading, problem):
    good = belief * problem.chance[tool, 1, reading]
    return good / (good + (1 - belief) * problem.chance[tool, 0, reading])


# ------------------------------------------------------------------ reference values


def value_of_seeing_all(problem):
    """Exact average return of an agent that sees every tool's quality before each step."""
    tools = problem.tools
    good, total = problem.start.copy(), 0.0
    states = np.array(np.meshgrid(*[[0, 1]] * tools, indexing="ij")).reshape(tools, -1)
    best = np.maximum(np.take_along_axis(problem.mean, states, 1).max(0), 0)
    for _ in range(STEPS):
        weight = np.prod(np.where(states == 1, good[:, None], 1 - good[:, None]), 0)
        total += (weight * best).sum()
        good = after_switch(good, problem.switch)
    return total


def value_of_best_plan(problem):
    """Exact average return of the best plan fixed in advance: at each step the tool that is best on average."""
    good, total = problem.start.copy(), 0.0
    for _ in range(STEPS):
        average = problem.mean[:, 0] + good * (problem.mean[:, 1] - problem.mean[:, 0])
        total += max(average.max(), 0)
        good = after_switch(good, problem.switch)
    return total


class Ceiling:
    """The ceiling U of Eq. (1) in the paper, for a known problem.

    Each use at step t costs an extra charge. The tools then separate, and each is solved alone over
    the belief that it is good. The value is convex in the belief, so straight lines between grid
    points can only overstate it: the result is an upper bound at any charges. The charges are
    chosen to make it small.
    """

    def __init__(self, problem, grid=401):
        self.problem, self.grid = problem, grid
        self.belief = np.linspace(0, 1, grid)
        self.unused, self.used, self.now = [], [], []
        for k in range(problem.tools):
            self.unused.append(self.place(after_switch(self.belief, problem.switch[k])))
            outcomes = []
            for y in range(LEVELS):
                chance = self.belief * problem.chance[k, 1, y] + (1 - self.belief) * problem.chance[k, 0, y]
                following = after_switch(after_reading(self.belief, k, y, problem), problem.switch[k])
                outcomes.append((chance, *self.place(following)))
            self.used.append(outcomes)
            self.now.append(problem.mean[k, 0] + self.belief * (problem.mean[k, 1] - problem.mean[k, 0]))
        found = minimize(
            self.value_and_slope,
            np.full(STEPS, 30.0),
            jac=True,
            bounds=[(0, None)] * STEPS,
            method="L-BFGS-B",
            options=dict(maxiter=200),
        )
        self.charges = found.x
        self.bound = self.value_and_slope(found.x)[0]

    def place(self, belief):
        """Grid cell of a belief, and the weight of the cell's upper end."""
        position = np.clip(belief, 0, 1) * (self.grid - 1)
        cell = np.minimum(position.astype(int), self.grid - 2)
        return cell, position - cell

    def value_and_slope(self, charges):
        """The bound at these charges, and its slope: 1 minus the expected number of uses, for each step."""
        total, slope = charges.sum(), np.ones(STEPS)
        self.values = np.zeros((self.problem.tools, STEPS + 1, self.grid))

        def read(values, cell, weight):
            return values[cell] * (1 - weight) + values[cell + 1] * weight

        for k in range(self.problem.tools):
            values = self.values[k]
            uses = np.zeros((STEPS, self.grid), bool)
            for t in range(STEPS - 1, -1, -1):
                later = sum(chance * read(values[t + 1], i, w) for chance, i, w in self.used[k])
                use = self.now[k] - charges[t] + later
                skip = read(values[t + 1], *self.unused[k])
                uses[t] = use > skip
                values[t] = np.maximum(use, skip)
            cell, weight = self.place(np.array([self.problem.start[k]]))
            total += read(values[0], cell, weight)[0]

            # how often the tool is used: the same steps run forwards
            mass = np.zeros(self.grid)
            mass[cell[0]] += 1 - weight[0]
            mass[cell[0] + 1] += weight[0]
            for t in range(STEPS):
                active = mass * uses[t]
                slope[t] -= active.sum()
                resting = mass - active
                following = np.zeros(self.grid)
                i, w = self.unused[k]
                np.add.at(following, i, resting * (1 - w))
                np.add.at(following, i + 1, resting * w)
                for chance, i, w in self.used[k]:
                    np.add.at(following, i, active * chance * (1 - w))
                    np.add.at(following, i + 1, active * chance * w)
                mass = following
        return total, slope

    def look_ahead_rule(self):
        """An agent that uses the tool whose reading is worth most, now and through what it teaches."""
        problem = self.problem

        def choose(state, t):
            worth = []
            for k in range(problem.tools):
                belief, later = state.belief[:, k], self.values[k, t + 1]
                gain = problem.mean[k, 0] + belief * (problem.mean[k, 1] - problem.mean[k, 0])
                learned = 0
                for y in range(LEVELS):
                    chance = belief * problem.chance[k, 1, y] + (1 - belief) * problem.chance[k, 0, y]
                    following = after_switch(after_reading(belief, k, y, problem), problem.switch[k])
                    learned = learned + chance * np.interp(following, self.belief, later)
                skipped = np.interp(after_switch(belief, problem.switch[k]), self.belief, later)
                worth.append(gain + learned - skipped)
            worth = np.array(worth).T
            return np.where(worth.max(1) > 0, worth.argmax(1) + 1, 0)

        return choose


# ------------------------------------------------------------------ simulation


class Episodes:
    """Simulated episodes: the quality and the reading of every tool at every step, used or not."""

    def __init__(self, problem, count, seed):
        random = np.random.default_rng(seed)
        tools = problem.tools
        quality = np.zeros((count, STEPS, tools), int)
        quality[:, 0] = random.random((count, tools)) < problem.start
        for t in range(1, STEPS):
            quality[:, t] = quality[:, t - 1] ^ (random.random((count, tools)) < problem.switch)
        self.problem, self.count, self.quality = problem, count, quality
        self.reading = draw_readings(problem, quality, random)
        self.reward = problem.reward[np.arange(tools), self.reading]

    def part(self, first, last):
        chosen = object.__new__(Episodes)
        chosen.problem, chosen.count = self.problem, last - first
        chosen.quality = self.quality[first:last]
        chosen.reading = self.reading[first:last]
        chosen.reward = self.reward[first:last]
        return chosen

    def repeated(self, times):
        """The same episodes once per option, so that every option can be tried on each."""
        copy = object.__new__(Episodes)
        copy.problem, copy.count = self.problem, self.count * times
        copy.quality = np.tile(self.quality, (times, 1, 1))
        copy.reading = np.tile(self.reading, (times, 1, 1))
        copy.reward = np.tile(self.reward, (times, 1, 1))
        return copy


def draw_readings(problem, quality, random):
    u = random.random(quality.shape)
    reading = np.zeros(quality.shape, int)
    for k in range(problem.tools):
        cumulative = problem.chance[k].cumsum(1)[quality[:, :, k]]
        reading[:, :, k] = (u[:, :, k, None] > cumulative[..., :-1]).sum(-1)
    return reading


class AgentState:
    """What each agent has seen: its belief, and for each tool the number of uses, the sum of the
    rewards, the last reward and the steps since the last use."""

    def __init__(self, count, problem):
        tools = problem.tools
        self.problem, self.t, self.count = problem, 0, count
        self.belief = np.tile(problem.start, (count, 1))
        self.uses = np.zeros((count, tools))
        self.earned = np.zeros((count, tools))
        self.last = np.zeros((count, tools))
        self.age = np.full((count, tools), 99.0)

    def repeated(self, times):
        copy = object.__new__(AgentState)
        copy.problem, copy.t, copy.count = self.problem, self.t, self.count * times
        for name in ("belief", "uses", "earned", "last", "age"):
            setattr(copy, name, np.tile(getattr(self, name), (times, 1)))
        return copy

    def features(self):
        """Input of a trained selector. The belief is not among them: it needs the true model."""
        step = np.full((self.count, 1), self.t)
        return np.c_[step, self.uses, self.earned / np.maximum(self.uses, 1), self.last, self.age]

    def step(self, episodes, t, action):
        """Use the chosen tools and return the rewards."""
        problem = self.problem
        i = np.where(action > 0)[0]
        k = action[i] - 1
        reward, reading = episodes.reward[i, t, k], episodes.reading[i, t, k]
        self.age += 1
        belief = self.belief[i, k]
        good = belief * problem.chance[k, 1, reading]
        self.belief[i, k] = good / (good + (1 - belief) * problem.chance[k, 0, reading])
        self.belief = after_switch(self.belief, problem.switch)
        self.uses[i, k] += 1
        self.earned[i, k] += reward
        self.last[i, k] = reward
        self.age[i, k] = 0
        self.t = t + 1
        result = np.zeros(self.count)
        result[i] = reward
        return result


def play(episodes, rule, state=None, first_step=0, first_action=None):
    """Total reward of a rule. The first action can be set by hand, to try an option."""
    state = AgentState(episodes.count, episodes.problem) if state is None else state
    total = np.zeros(episodes.count)
    for t in range(first_step, STEPS):
        given = first_action is not None and t == first_step
        total += state.step(episodes, t, first_action if given else rule(state, t))
    return total
