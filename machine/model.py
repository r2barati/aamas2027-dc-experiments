"""A machine that wears out unseen.

At each step the agent may buy an inspection, cheap and often wrong or dear and mostly right. Then it
runs or repairs the machine. Running shows an output level that hints at wear, and a worn machine may
break down. A breakdown is seen, costs money and leaves the machine as new; so does a repair.
"""

from dataclasses import dataclass

import numpy as np

STEPS, OUTPUTS, GRID = 30, 4, 201
WORN = np.linspace(0, 1, GRID)  # beliefs that the machine is worn


@dataclass
class MachineProblem:
    chance: np.ndarray  # [worn, output]: chance of each output level
    wear: float  # chance per step that a good machine becomes worn
    fail: float  # chance per step that a worn machine breaks down
    output: np.ndarray  # income of each output level
    breakdown_cost: float
    repair_cost: float
    accuracy: np.ndarray  # chance that each inspection is right
    price: np.ndarray  # of each inspection


def draw_problem(seed):
    random = np.random.default_rng(seed)
    distance = random.uniform(0.3, 1.2)
    levels = np.arange(OUTPUTS)
    good, worn = (np.exp(-0.5 * (levels - mean) ** 2) for mean in (1.5 + distance / 2, 1.5 - distance / 2))
    return MachineProblem(
        chance=np.stack([good / good.sum(), worn / worn.sum()]),
        wear=random.uniform(0.03, 0.2),
        fail=random.uniform(0.05, 0.4),
        output=np.linspace(0.4, 1.6, OUTPUTS),
        breakdown_cost=random.uniform(2, 10),
        repair_cost=random.uniform(0.5, 3),
        accuracy=np.array([random.uniform(0.65, 0.85), random.uniform(0.9, 0.98)]),
        price=np.array([random.uniform(0.02, 0.12), random.uniform(0.08, 0.4)]),
    )


def income_without_wear(problem):
    """What the machine would earn if it never wore out: the unit of all results."""
    return STEPS * problem.chance[0] @ problem.output


def read(values, belief):
    """Values between grid points, by straight lines."""
    position = np.clip(belief, 0, 1) * (GRID - 1)
    cell = np.minimum(position.astype(int), GRID - 2)
    weight = position - cell
    return values[..., cell] * (1 - weight) + values[..., cell + 1] * weight


class Solver:
    """Exact values over the belief that the machine is worn. The value is convex in the belief, so straight
    lines can only overstate it: with every inspection allowed, the result is a ceiling."""

    def __init__(self, problem):
        self.problem = p = problem
        running = WORN * (1 - p.fail)  # worn, and no breakdown
        self.chance = (1 - WORN)[:, None] * p.chance[0] + running[:, None] * p.chance[1]
        after = running[:, None] * p.chance[1] / self.chance
        self.following = after + (1 - after) * p.wear
        self.breakdown = WORN * p.fail
        self.now = self.chance @ p.output - WORN * p.fail * p.breakdown_cost
        self.answers = []  # for each inspection: (chance of the answer, belief after it), "good" and "worn"
        for a in p.accuracy:
            for_kind = []
            for says_worn in (0, 1):
                worn = WORN * (a if says_worn else 1 - a)
                good = (1 - WORN) * (1 - a if says_worn else a)
                for_kind.append((worn + good, worn / np.maximum(worn + good, 1e-300)))
            self.answers.append(for_kind)

    def one_step(self, later):
        """Value of no, the cheap and the dear inspection; and how much running is better than repairing."""
        p = self.problem
        as_new = read(later, np.array([p.wear]))[0]
        run = self.now + (self.chance * read(later, self.following)).sum(1) + self.breakdown * as_new
        repair = -p.repair_cost + as_new
        best = np.maximum(run, repair)
        options = [best]
        for k in (0, 1):
            options.append(
                sum(chance * read(best, belief) for chance, belief in self.answers[k]) - p.price[k]
            )
        return np.stack(options), run - repair

    def value(self, plan=None, keep=False):
        """Average income. plan: None for the best use of inspections, or a fixed list with one choice per
        step. keep: also store the values that an agent needs to act."""
        values, options, runs = np.zeros(GRID), [], []
        for t in range(STEPS - 1, -1, -1):
            option, run = self.one_step(values)
            values = option.max(0) if plan is None else option[plan[t]]
            options.append(option)
            runs.append(run)
        if keep:
            self.option_value, self.run_advantage = np.stack(options[::-1]), np.stack(runs[::-1])
        return float(read(values, np.array([self.problem.wear]))[0])
