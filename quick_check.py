"""Runs a few problems of each study again and compares them with the saved results. About 5 minutes.

python quick_check.py                 all studies
python quick_check.py stock exams     only these

Every value should agree to 9 digits. One exception is allowed: the stock selectors pay for their measured
computing time, so their gain may differ by up to 0.01 points on another computer.
"""

import sys
import time
from pathlib import Path

import numpy as np

import exams.run
import guarantee.run
import machine.run
import shared_analyst.run
import stock.run
import tools.run
from common.parallel import run_all
from common.tables import plain, read_table

HERE = Path(__file__).parent


def flat(parts):
    return [row for part in parts for row in part]


def compare(name, rows, path, keys, looser=()):
    """Largest difference between new rows and the saved rows with the same keys."""
    saved = read_table(HERE / path)
    places = {tuple(str(saved[k][i]) for k in keys): i for i in range(len(saved[keys[0]]))}
    worst, worst_allowed = 0.0, 0.0
    for row in rows:
        i = places[tuple(str(plain(row[k])) for k in keys)]
        for column, value in row.items():
            old = saved[column][i]
            if value is None or isinstance(value, str):
                same = old == value if isinstance(value, str) else np.isnan(old)
                worst = worst if same else np.inf
                continue
            difference = abs(float(value) - old) / max(1.0, abs(old))
            if column in looser:
                worst_allowed = max(worst_allowed, difference)
            else:
                worst = max(worst, difference)
    good = worst < 1e-9 and worst_allowed < 0.01
    note = f"; with computing time {worst_allowed:.1e}" if looser else ""
    print(
        f"{'ok   ' if good else 'WRONG'} | {name} | {len(rows)} rows | largest difference {worst:.1e}{note}",
        flush=True,
    )
    return good


def check_guarantee():
    rows = flat(run_all(guarantee.run.run_problem, [(1, 0), (2, 0)]))
    return compare(
        "guarantee", rows, "guarantee/results/two_tools.csv", ("test", "problem", "truth", "episodes")
    )


def check_tools():
    rows = run_all(tools.run.run_problem, [(2, 0), (6, 0)])
    return compare("tools", rows, "tools/results/tools.csv", ("tools", "problem"))


def check_stock():
    keys, results = ("product", "setting"), "stock/results/"
    looser = ("gain", "gain_margin")
    first = compare("stock, known model", stock.run.test_product(0), results + "exact.csv", keys, looser)
    rows = stock.run.bounds_from_logs(0)
    return first & compare("stock, from logs", rows, results + "from_logs.csv", (*keys, "episodes"))


def check_machine():
    rows = run_all(machine.run.run_problem, [0, 1])
    return compare("machine", rows, "machine/results/machine.csv", ("problem",))


def check_exams():
    found = run_all(exams.run.run_problem, range(3))
    first = compare("exams, problems", [p for p, _ in found], "exams/results/problems.csv", ("problem",))
    rows, keys = flat(lines for _, lines in found), ("problem", "set", "topic")
    return first & compare("exams, gains", rows, "exams/results/gains_by_topic.csv", keys)


def check_shared_analyst():
    rows = run_all(shared_analyst.run.run_problem, [0, 1])
    return compare("shared analyst", rows, "shared_analyst/results/shared.csv", ("problem",))


def check_sales():
    """Needs the sales file: see data/README.md."""
    import sales.run

    if (
        not (HERE / "data" / "m5.npz").exists()
        and not (HERE / "data" / "sales_train_evaluation.csv").exists()
    ):
        print("left out | sales | the sales file is not in data/ (see data/README.md)")
        return True
    rows, path = sales.run.simulated(3), "sales/results/simulated_reports.csv"
    first = compare("sales, simulated reports", rows, path, ("product", "weeks_before"))
    return first & compare(
        "sales, first forecast", sales.run.first(3), "sales/results/first_forecast.csv", ("product",)
    )


CHECKS = dict(
    guarantee=check_guarantee,
    tools=check_tools,
    stock=check_stock,
    machine=check_machine,
    exams=check_exams,
    shared_analyst=check_shared_analyst,
    sales=check_sales,
)

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(CHECKS)
    if not set(wanted) <= set(CHECKS):
        sys.exit(__doc__)
    results = []
    for name in wanted:
        start = time.time()
        results.append(CHECKS[name]())
        print(f"      | {name}: {time.time() - start:.0f} seconds", flush=True)
    print("\nAll agree." if all(results) else "\nSome values differ.")
    sys.exit(not all(results))
