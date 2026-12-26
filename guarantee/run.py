"""Does the guaranteed ceiling ever fall below the best possible return V*?

python -m guarantee.run report              reads results/two_tools.csv
python -m guarantee.run test                runs all problems again (minutes); --problems 2 runs the first two
python -m guarantee.run checks              numerical checks of the proof (minutes)
"""

import argparse
from pathlib import Path

import numpy as np

from common.parallel import run_all
from common.tables import read_table, write_table
from guarantee import two_tools
from guarantee.bound import ceiling_and_seeing_floor, count_logs, guaranteed_ceiling
from tools.simulator import load_problems, value_of_seeing_all

RESULTS = Path(__file__).with_name("results") / "two_tools.csv"
SEEDS = {1: 60_000_000, 2: 62_000_000}  # first test, second test with new problems
KINDS = {1: (*two_tools.COVERED, two_tools.NOT_COVERED), 2: two_tools.COVERED}
EPISODES = (100, 1000, 10000)


def run_problem(job):
    """One drawn problem under each kind of truth, with three sizes of logs."""
    test, number = job
    problem, seed = load_problems(f"guarantee_{test}")[number], SEEDS[test]
    rows = []
    for q, kind in enumerate(KINDS[test]):
        matrix = two_tools.switching_matrix(problem, kind)
        if kind == "symmetric":
            seeing, best, error = value_of_seeing_all(problem), two_tools.best_return(problem), 0.0
        else:
            episodes = two_tools.simulate(
                problem, 40000 if test == 1 else 20000, seed + 700_000 + 10 * number + q, matrix
            )
            earned = two_tools.near_best_agent(problem, matrix)(episodes)
            seeing = two_tools.return_when_seeing_all(problem, episodes)
            best, error = earned.mean(), earned.std() / episodes.count**0.5
        for count in EPISODES:
            logs = two_tools.simulate(problem, count, seed + 600_000 + 10 * number + q, matrix)
            if test == 1:
                levels = problem.reward.shape[1]
                found = guaranteed_ceiling(count_logs(logs.quality, logs.reading, levels), problem.reward)
            else:
                found = ceiling_and_seeing_floor(logs.quality, logs.reading, problem.reward)
            rows.append(
                dict(
                    test=test,
                    problem=number,
                    truth=kind,
                    covered=int(kind in two_tools.COVERED),
                    episodes=count,
                    seeing_all=seeing,
                    best=best,
                    best_standard_error=error,
                    guaranteed=found["guaranteed"],
                    fitted=found["fitted"] if test == 1 else None,
                    seeing_floor=found["seeing_floor"],
                )
            )
    return rows


def report(table):
    """A ceiling counts as too low if it is below V* less 1.96 standard errors of the simulation."""
    best = table["best"] - 1.96 * table["best_standard_error"]
    print("Ceilings below the best possible return V*\n")
    print("| Test | Truth | Episodes | Problems | Guaranteed | Fitted model |")
    print("|---|---|---|---|---|---|")
    for test in (1, 2):
        for covered, name in ((1, "independent tools"), (0, "tools fail together (not covered)")):
            for count in EPISODES:
                here = (table["test"] == test) & (table["covered"] == covered) & (table["episodes"] == count)
                if here.any():
                    low = (table["guaranteed"] < best)[here].sum()
                    known = here & ~np.isnan(table["fitted"])
                    fitted = (table["fitted"] < best)[known].sum() if known.any() else "not computed"
                    print(f"| {test} | {name} | {count:,} | {here.sum()} | {low} | {fitted} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "test", "checks"))
    parser.add_argument("--problems", type=int, default=40, help="how many of the 40 drawn problems per test")
    parser.add_argument("--output", default="two_tools_rerun.csv", help="where `test` writes its table")
    options = parser.parse_args()
    if options.what == "report":
        report(read_table(RESULTS))
    elif options.what == "test":
        jobs = [(test, number) for test in SEEDS for number in range(options.problems)]
        rows = [row for part in run_all(run_problem, jobs) for row in part]
        write_table(options.output, rows)
        report({name: np.array([row[name] for row in rows]) for name in rows[0]})
    else:
        from guarantee.checks import run_checks

        run_checks()


if __name__ == "__main__":
    main()
