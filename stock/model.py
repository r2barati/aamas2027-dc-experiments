"""One product with a hidden demand regime, small enough to solve exactly.

Weekly demand comes from one of two regimes, low or high, that switch without being seen. Before each
weekly order the agent may buy a report on the regime: a cheap one that is often wrong, or a dear one
that is mostly right. Then it orders. Unsold stock costs money, and so do missed sales.

Demand is counted in lots of a quarter of the product's average week and capped at 10 lots. The laws of
demand and the switching rates of 903 products were fitted to recorded sales (data/stock_models.json).
"""

import ctypes
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from common.compile_c import DOUBLE, DOUBLES, INT, INTS, load_c

WEEKS, DEMANDS = 20, 11
LOWEST, HIGHEST = -12, 18  # stock; negative means orders waiting
STOCKS = np.arange(LOWEST, HIGHEST + 1)
FIRST_STOCK = 4
MODEL_FILE = Path(__file__).parents[1] / "data" / "stock_models.json"
FAST = ("-ffast-math", "-fno-finite-math-only")


class CModel(ctypes.Structure):
    _fields_ = [
        ("stocks", INT),
        ("beliefs", INT),
        ("demands", INT),
        ("q", DOUBLES),
        ("now", DOUBLES),
        ("next_cell", INTS),
        ("next_stock", INTS),
        ("w", DOUBLES),
        ("answer_chance", DOUBLES),
        ("answer_cell", INTS),
        ("answer_weight", DOUBLES),
        ("price", DOUBLES),
    ]


LIBRARY = load_c(Path(__file__).with_name("weeks.c"), flags=FAST)
LIBRARY.run.restype = LIBRARY.improve.restype = LIBRARY.charged.restype = DOUBLE
LIBRARY.run.argtypes = [ctypes.POINTER(CModel), INT, INTS, INT, INT, DOUBLE, DOUBLES, DOUBLES]
LIBRARY.improve.argtypes = [ctypes.POINTER(CModel), INT, INTS, INT, INT, DOUBLE]
LIBRARY.charged.argtypes = [ctypes.POINTER(CModel), INT, DOUBLES, INT, INT, DOUBLE, DOUBLES, DOUBLES, DOUBLES]


@dataclass
class StockProblem:
    demand: np.ndarray  # [regime, level]: chance of each weekly demand; regime 1 is high
    rise: float  # chance per week that a low regime becomes high
    fall: float  # chance per week that a high regime becomes low
    holding: float  # cost of a lot left at the end of a week
    shortage: float  # cost of a lot missing at the end of a week
    price: np.ndarray  # of the cheap and the dear report
    accuracy: np.ndarray  # chance that each report names the regime correctly
    high: float = None  # chance of the high regime in the first week

    def __post_init__(self):
        self.price, self.accuracy = np.array(self.price), np.array(self.accuracy)
        if self.high is None:
            self.high = self.rise / (self.rise + self.fall)


def load_models():
    """Fitted demand laws and switching rates of all products."""
    with open(MODEL_FILE) as file:
        stored = json.load(file)
    return [dict(demand=np.array(m["demand"]), rise=m["rise"], fall=m["fall"]) for m in stored]


def make_problem(model, holding, shortage, price, accuracy=(0.75, 0.95)):
    return StockProblem(**model, holding=holding, shortage=shortage, price=price, accuracy=accuracy)


def as_doubles(array):
    return array.ctypes.data_as(DOUBLES)


def as_ints(array):
    return array.ctypes.data_as(INTS)


class Solver:
    """Exact values on a grid of beliefs. The value is convex in the belief, so straight lines between grid
    points can only overstate it."""

    def __init__(self, problem, grid=101):
        self.problem, self.grid = problem, grid
        self.belief = b = np.linspace(0, 1, grid)
        levels = np.arange(DEMANDS)
        self.chance = b[:, None] * problem.demand[1] + (1 - b[:, None]) * problem.demand[0]
        after = b[:, None] * problem.demand[1] / self.chance
        following = after * (1 - problem.fall) + (1 - after) * problem.rise
        self.next_cell, self.next_weight = self.place(following)
        left = STOCKS[:, None] - levels
        income = levels - problem.holding * np.maximum(left, 0) - problem.shortage * np.maximum(-left, 0)
        self.next_stock = np.clip(left, LOWEST, HIGHEST) - LOWEST
        self.now = income @ self.chance.T
        self.answers = self.report_answers()
        self.c_model = None

    def report_answers(self):
        """For each report and answer (low, high): its chance at each belief, and the belief after it."""
        b, found = self.belief, []
        for accuracy in self.problem.accuracy:
            for says_high in (0, 1):
                if_high, if_low = (accuracy, 1 - accuracy) if says_high else (1 - accuracy, accuracy)
                chance = b * if_high + (1 - b) * if_low
                found.append((chance, *self.place(b * if_high / np.maximum(chance, 1e-300))))
        return found

    def place(self, belief):
        position = np.clip(belief, 0, 1) * (self.grid - 1)
        cell = np.minimum(position.astype(int), self.grid - 2)
        return cell, position - cell

    def prepare(self):
        """Hand the arrays to the C code once."""
        if self.c_model is not None:
            return

        def fixed(array, kind):
            return np.ascontiguousarray(array, dtype=kind)

        self.arrays = [
            fixed(self.chance, float),
            fixed(self.now, float),
            fixed(self.next_cell, np.int32),
            fixed(self.next_stock, np.int32),
            fixed(self.next_weight, float),
            fixed([answer[0] for answer in self.answers], float),
            fixed([answer[1] for answer in self.answers], np.int32),
            fixed([answer[2] for answer in self.answers], float),
            fixed(self.problem.price, float),
        ]
        pointers = [as_doubles(a) if a.dtype == float else as_ints(a) for a in self.arrays]
        self.c_model = CModel(len(STOCKS), self.grid, DEMANDS, *pointers)
        cell, weight = self.place(np.array(self.problem.high))
        self.start = (FIRST_STOCK - LOWEST, int(cell), float(weight))

    def value(self, plan=None, keep=False):
        """Average return over 20 weeks. plan: None for the best use of reports, or a fixed list with one
        choice per week (0 none, 1 cheap, 2 dear). keep: also store the value of every report and order."""
        self.prepare()
        plan = None if plan is None else np.array(plan, np.int32)
        reports = orders = None
        if keep:
            self.report_value = np.zeros((WEEKS, 3, len(STOCKS), self.grid))
            self.order_value = np.zeros((WEEKS, len(STOCKS), self.grid))
            reports, orders = as_doubles(self.report_value), as_doubles(self.order_value)
        given = None if plan is None else as_ints(plan)
        return LIBRARY.run(self.c_model, WEEKS, given, *self.start, reports, orders)

    def improve(self, plan):
        self.prepare()
        plan = np.array(plan, np.int32)
        value = LIBRARY.improve(self.c_model, WEEKS, as_ints(plan), *self.start)
        return value, plan.tolist()

    def best_plan(self):
        """Best list of reports fixed in advance: five starts, each improved one week at a time."""
        starts = [[a] * WEEKS for a in (0, 1, 2)]
        starts += [[a if t % 2 == 0 else 0 for t in range(WEEKS)] for a in (1, 2)]
        return self.best_of(starts)

    def best_of(self, starts):
        return max((self.improve(start) for start in starts), key=lambda found: found[0])


def value_when_regime_is_seen(problem, grid):
    """Average return if a free report always named the regime."""
    seen = replace(problem, price=np.zeros(2), accuracy=np.array([0.75, 1 - 1e-9]))
    return Solver(seen, grid).value([2] * WEEKS)


def average_demand(problem):
    """Demand over 20 weeks. No agent can change it."""
    law = problem.high * problem.demand[1] + (1 - problem.high) * problem.demand[0]
    return WEEKS * law @ np.arange(DEMANDS)
