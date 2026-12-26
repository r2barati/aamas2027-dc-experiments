"""A machine that wears out unseen: does headroom foretell what a trained selector gains?

python -m machine.run report         reads results/machine.csv
python -m machine.run test           runs all 100 problems again (an hour); --problems 1 runs the first
python -m machine.run check          compares the simulation with the exact solver (a minute)

All values are in percent of what the machine would earn if it never wore out.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from common.parallel import run_all
from common.statistics import (
    interval,
    mean_and_margin,
    rank_correlation,
    show,
    text_order,
)
from common.tables import read_table, write_table
from machine.agents import (
    NEVER,
    SIMPLE_RULES,
    Chances,
    between,
    exact_best,
    follow,
    play,
    train,
    tuned,
)
from machine.model import STEPS, Solver, draw_problem, income_without_wear
from machine.plans import first_search, second_search

RESULTS = Path(__file__).with_name("results") / "machine.csv"
SEED = 80_000_000
CHEAPER = ("hindsight", "one_inspection", "uncertainty")


def solved(problem, plan):
    solver = Solver(problem)
    return solver, solver.value(plan, keep=True)


def cheaper_forecasts(problem, never, plan):
    """Simple numbers known before training. `plan` in percent."""
    solver, unit = Solver(problem), 100 / income_without_wear(problem)
    seen = replace(problem, price=np.zeros(2), accuracy=np.array([0.75, 1 - 1e-9]))
    single = [[0] * t + [k] + [0] * (STEPS - 1 - t) for t in range(STEPS) for k in (1, 2)]
    worn = 1 - (1 - problem.wear) ** 5
    return dict(
        hindsight=unit * (Solver(seen).value([2] * STEPS) - never) - plan,
        one_inspection=unit * max(max(solver.value(p) for p in single) - never, 0),
        uncertainty=(worn * (1 - worn)) ** 0.5 * problem.fail * problem.breakdown_cost,
    )


def run_problem(number):
    """Every agent uses the rule for running or repairing that is best for its own way of inspecting; the
    selectors use that of the best agent. Gains were measured over the plan of the first search and are
    corrected by the exact difference between the two plans."""
    problem = draw_problem(SEED + number)
    solver, never = solved(problem, NEVER)
    best_solver, best = solved(problem, None)
    first_value, first_plan = first_search(solver)
    plan_solver, _ = solved(problem, first_plan)
    second_value, _ = second_search(solver)
    unit = 100 / income_without_wear(problem)
    first, second = unit * (first_value - never), unit * (second_value - never)
    plan, ceiling = max(first, second), unit * (best - never)

    seed = SEED * 7 + 1000 * number
    validation, new = Chances(4000, seed + 500), Chances(30000, SEED * 11 + 5000 + number)
    small = tuned(best_solver, train(best_solver, 1500, seed, 2, 50, False), validation)
    large = tuned(best_solver, train(best_solver, 3000, seed + 100, 3, 80, True), validation)
    simple = max(SIMPLE_RULES, key=lambda c: play(validation, between(*c), best_solver).mean())
    earned = dict(
        selector=play(new, large, best_solver),
        small_selector=play(new, small, best_solver),
        simple_rule=play(new, between(*simple), best_solver),
        exact_best=play(new, exact_best(best_solver), best_solver),
    )
    by_plan = play(new, follow(first_plan), plan_solver)
    gains = {name: mean_and_margin(unit * (value - by_plan)) for name, value in earned.items()}
    return dict(
        problem=number,
        without_inspections=never,
        ceiling=ceiling,
        plan=plan,
        plan_first_search=first,
        headroom=ceiling - plan,
        **cheaper_forecasts(problem, never, plan),
        gain=gains["selector"][0] - (plan - first),
        gain_margin=gains["selector"][1],
        **{f"gain_{name}": gains[name][0] - (plan - first) for name in list(gains)[1:]},
    )


def report(table):
    order = text_order(table["problem"])
    table = {name: column[order] for name, column in table.items()}
    gain, headroom, count = table["gain"], table["headroom"], len(table["gain"])
    random = np.random.default_rng(0)
    draws = [random.integers(0, count, count) for _ in range(2000)]
    spread = interval([rank_correlation(headroom[i], gain[i]) for i in draws])
    print(f"{count} problems. Rank correlation with the selector's gain:\n")
    print(f"- headroom: {rank_correlation(headroom, gain):.2f} {show(spread)}")
    for name in CHEAPER:
        ahead = [
            rank_correlation(headroom[i], gain[i]) - rank_correlation(table[name][i], gain[i]) for i in draws
        ]
        print(
            f"- {name}: {rank_correlation(table[name], gain):.2f}; headroom ahead by {show(interval(ahead))}"
        )
    better = table["plan"] - table["plan_first_search"]
    print(f"\nHeadroom {headroom.mean():.2f} on average, gain {gain.mean():.2f}")
    print(
        f"The second search found a better plan in {(better > 1e-3).sum()} problems, by at most {better.max():.2f}"
    )


def check():
    """The simulation must earn what the exact solver says."""
    for number in range(6):
        problem = draw_problem(70_000_000 + number)
        never, value = solved(problem, NEVER)
        best, ceiling = solved(problem, None)
        chances = Chances(200_000, 5)
        a, a_margin = mean_and_margin(play(chances, follow(NEVER), never))
        b, b_margin = mean_and_margin(play(chances, exact_best(best), best))
        print(
            f"never: exact {value:.3f}, simulated {a:.3f} ± {a_margin:.3f}; "
            f"best: ceiling {ceiling:.3f}, simulated {b:.3f} ± {b_margin:.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "test", "check"))
    parser.add_argument("--problems", type=int, default=100)
    parser.add_argument("--output", default="machine_rerun.csv", help="where `test` writes its table")
    options = parser.parse_args()
    if options.what == "report":
        report(read_table(RESULTS))
    elif options.what == "check":
        check()
    else:
        write_table(options.output, run_all(run_problem, range(options.problems)))
        report(read_table(options.output))


if __name__ == "__main__":
    main()
