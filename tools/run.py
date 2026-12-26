"""Simulated tools: does headroom, bounded from logs alone, foretell what a trained selector gains?

python -m tools.run report           reads results/tools.csv
python -m tools.run test             runs all 100 problems again (minutes); --problems 2 runs two of each size

Forecast and selector use the same 3,000 logged episodes. Gains are measured on 12,000 new ones.
"""

import argparse
from pathlib import Path

import numpy as np

from common.parallel import run_all
from common.statistics import interval, rank_correlation, show, thirds
from common.tables import read_table, write_table
from guarantee.two_tools import best_return
from tools.forecasts import forecasts_from_logs
from tools.selector import train_selector
from tools.simulator import (
    Ceiling,
    Episodes,
    load_problems,
    play,
    value_of_best_plan,
    value_of_seeing_all,
)

RESULTS = Path(__file__).with_name("results") / "tools.csv"
SEED = 74_000_000
PROBLEMS = {2: 60, 6: 40}  # number of tools: number of problems
EPISODES = (1000, 3000, 10000)
FORECASTS = ("guaranteed", "fitted", "hindsight", "results", "one_use", "uncertainty", "spread")
CHEAPER = FORECASTS[2:]


def run_problem(job):
    tools, number = job
    problem = load_problems(f"tools_{tools}")[number]
    place = 1000 * tools + number
    ceiling = Ceiling(problem, 201)
    plan = value_of_best_plan(problem)
    logs = Episodes(problem, max(EPISODES), SEED + 100_000 + place)
    new = Episodes(problem, 12000, SEED + 300_000 + place)
    row = dict(
        tools=tools,
        problem=number,
        seeing_all=value_of_seeing_all(problem),
        plan=plan,
        ceiling=ceiling.bound,
        best=best_return(problem) if tools == 2 else None,
    )
    for count in EPISODES:
        found = forecasts_from_logs(logs.quality[:count], logs.reading[:count], problem.reward)
        row.update({f"{name}_{count}": value for name, value in found.items()})
    agents = dict(
        look_ahead=ceiling.look_ahead_rule(),
        trained_1000=train_selector(logs, 1000, SEED + 7 * number),
        trained_3000=train_selector(logs, 3000, SEED + 7 * number + 3),
    )
    for name, rule in agents.items():
        gain = play(new, rule) - plan
        row[f"gain_{name}"] = gain.mean()
        row[f"gain_{name}_margin"] = 1.96 * gain.std() / new.count**0.5
    return row


def report(table):
    """All numbers in percent of what seeing every quality earns."""
    count, unit = len(table["problem"]), 100 / table["seeing_all"]
    gain = unit * table["gain_trained_3000"]
    print(f"{count} problems. Rank correlation of each forecast (3,000 episodes) with the selector's gain:\n")
    draws = np.random.default_rng(1).integers(0, count, (4000, count))
    for name in FORECASTS:
        x = table[f"{name}_3000"] / table["seeing_all_3000"]
        spread = interval([rank_correlation(x[i], gain[i]) for i in draws])
        print(f"- {name}: {rank_correlation(x, gain):.2f} {show(spread)}")

    best = table["hindsight_3000"] / table["seeing_all_3000"]
    print()
    for name in FORECASTS[:2]:
        x = table[f"{name}_3000"] / table["seeing_all_3000"]
        ahead = [rank_correlation(x[i], gain[i]) - rank_correlation(best[i], gain[i]) for i in draws]
        print(f"{name} headroom ahead of the best cheaper forecast, hindsight, by {show(interval(ahead))}")

    bound = table["guaranteed_3000"] / table["seeing_all_3000"]
    print("\nGain by thirds of the bound:", ", ".join(f"{gain[i].mean():.1f}" for i in thirds(bound)))

    two = table["tools"] == 2
    if two.any():
        true = (table["best"] - table["plan"])[two]
        print(f"\nTwo tools, {two.sum()} problems: true headroom {(unit[two] * true).mean():.1f} on average")
        print("| Episodes | Guaranteed bound, mean | Bound too low | Fitted headroom too low |")
        print("|---|---|---|---|")
        for n in EPISODES:
            limit = true - 0.003 * table["seeing_all"][two]
            low = [(table[f"{name}_{n}"][two] < limit).sum() for name in ("guaranteed", "fitted")]
            mean = (unit * table[f"guaranteed_{n}"])[two].mean()
            print(f"| {n:,} | {mean:.1f} | {low[0]} | {low[1]} |")
    small = unit * table["guaranteed_3000"] <= 20
    if small.any():
        print(
            f"\nHeadroom of 20 or less guaranteed in {small.sum()} problems; largest gain there {gain[small].max():.1f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "test"))
    parser.add_argument("--problems", type=int, default=60, help="at most this many problems of each size")
    parser.add_argument("--output", default="tools_rerun.csv", help="where `test` writes its table")
    options = parser.parse_args()
    if options.what == "report":
        report(read_table(RESULTS))
        return
    jobs = [(tools, n) for tools, count in PROBLEMS.items() for n in range(min(count, options.problems))]
    rows = run_all(run_problem, jobs)
    write_table(options.output, rows)
    report(read_table(options.output))


if __name__ == "__main__":
    main()
