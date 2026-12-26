"""10 or 30 agents share one analyst who writes 1 or 3 reports a week. How should they decide who asks?

python -m shared_analyst.run report    reads results/shared.csv
python -m shared_analyst.run test      runs all 48 problems again (minutes); --problems 1 runs the first
"""

import argparse
from pathlib import Path

import numpy as np

from common.parallel import run_all
from common.statistics import interval, mean_and_margin, rank_correlation
from common.tables import read_table, write_table
from shared_analyst.team import (
    NEVER,
    Orders,
    Team,
    ask_if_worth_it,
    coordinator,
    simulate,
    take_turns,
)
from stock.agents import Futures, Planner
from stock.model import WEEKS, load_models, make_problem

RESULTS = Path(__file__).with_name("results") / "shared.csv"
SEED = 72_000_000
WAYS = ("coordinator", "prices", "selfish", "turns")
EPISODES = 3000


def run_problem(number):
    """Agents, reports a week and costs alternate over the problems; the products are drawn at random from
    those not used to build the stock experiment."""
    models = load_models()
    usable = np.random.default_rng(0).permutation(len(models))[20:]
    agents, reports = (10, 30)[number % 2], (1, 3)[number // 2 % 2]
    costs = ((0.5, 2.0), (0.3, 1.0))[number // 4 % 2]
    products = np.random.default_rng(SEED + number).choice(usable, agents, replace=False)
    problems = [make_problem(models[i], *costs, (0.05, 0.15)) for i in products]
    team = Team(problems, reports)
    plan_value, plan = team.best_plan()
    unit = 100 / team.never

    futures = [Futures(p, EPISODES, SEED + 1_000_000 + 1000 * number + q) for q, p in enumerate(problems)]
    without = [Planner(solver, NEVER) for solver in team.solvers]
    charged = [Orders(values, team.grid) for values in team.order_value]
    alone = [Planner(solver, None) for solver in team.solvers]
    alone_values = [planner.report_value for planner in alone]
    lots = [np.random.default_rng([SEED, number, q]) for q in (1, 2)]
    ways = dict(
        coordinator=(coordinator(team), charged),
        prices=(ask_if_worth_it(team.report_value, team, lots[0]), charged),
        selfish=(ask_if_worth_it(alone_values, team, lots[1]), alone),
        turns=(take_turns(alone_values, team), alone),
    )
    by_plan = simulate(team, futures, lambda t, shops: np.repeat(plan[:, t : t + 1], EPISODES, 1), without)
    row = dict(
        problem=number,
        agents=agents,
        reports_a_week=reports,
        holding=costs[0],
        shortage=costs[1],
        ceiling=unit * (team.ceiling - team.never),
        plan=unit * (plan_value - team.never),
        headroom=unit * (team.ceiling - plan_value),
    )
    for name, (choose, orders) in ways.items():
        used = []

        def counted(t, shops, choose=choose, used=used):
            action = choose(t, shops)
            used.append((action > 0).sum() / EPISODES)
            return action

        gain, margin = mean_and_margin(unit * (simulate(team, futures, counted, orders) - by_plan))
        row[f"gain_{name}"], row[f"gain_{name}_margin"] = gain, margin
        row[f"time_used_{name}"] = sum(used) / (WEEKS * reports)
    return row


def report(table):
    headroom, count = table["headroom"], len(table["headroom"])
    print(f"{count} problems. Gain over the best joint plan, in percent of the return without reports:\n")
    print("| Agents | Reports a week | Headroom | " + " | ".join(WAYS) + " |")
    print("|---|---|---|" + "---|" * len(WAYS))
    for agents in (10, 30):
        for reports in (1, 3):
            here = (table["agents"] == agents) & (table["reports_a_week"] == reports)
            if here.any():
                gains = " | ".join(f"{table['gain_' + way][here].mean():.2f}" for way in WAYS)
                print(f"| {agents} | {reports} | {headroom[here].mean():.2f} | {gains} |")
    print("\nShare of the headroom reached:")
    draws = np.random.default_rng(0).integers(0, count, (4000, count))
    for way in WAYS:
        gain = table["gain_" + way]
        low, high = interval(100 * gain[draws].sum(1) / headroom[draws].sum(1))
        print(
            f"- {way}: {100 * gain.sum() / headroom.sum():.0f}% [{low:.0f}, {high:.0f}]; rank correlation of "
            f"headroom with the gain {rank_correlation(headroom, gain):.2f}"
        )
    above = sum((table["gain_" + way] - table[f"gain_{way}_margin"] > headroom).sum() for way in WAYS)
    print(f"\nGains above the ceiling beyond chance: {above} of {count * len(WAYS)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "test"))
    parser.add_argument("--problems", type=int, default=48)
    parser.add_argument("--output", default="shared_rerun.csv", help="where `test` writes its table")
    options = parser.parse_args()
    if options.what == "report":
        report(read_table(RESULTS))
    else:
        write_table(options.output, run_all(run_problem, range(options.problems)))
        report(read_table(options.output))


if __name__ == "__main__":
    main()
