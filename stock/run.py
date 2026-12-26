"""Stock with a hidden demand regime: does headroom foretell what a trained selector gains?

python -m stock.run report           reads results/exact.csv and results/from_logs.csv
python -m stock.run test             trains and tests the selectors on all 480 problems again (half an hour)
python -m stock.run logs             computes all bounds from logs alone again (half an hour)

--products 1 runs only the first of the 120 products. Each product gives four problems, one for each
combination of costs and report prices. All values are in percent of the return without reports.
"""

import argparse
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
from stock.agents import (
    NEVER,
    Futures,
    Planner,
    exact_best,
    follow,
    play,
    tuned_selector,
)
from stock.forecasts import forecasts_from_logs, forecasts_from_model
from stock.model import (
    Solver,
    average_demand,
    load_models,
    make_problem,
    value_when_regime_is_seen,
)

FOLDER = Path(__file__).with_name("results")
SETTINGS = [(costs, prices) for costs in ((0.2, 0.6), (0.5, 2.0)) for prices in ((0.05, 0.15), (0.1, 0.3))]
EPISODES = (100, 1000, 10000)
SEED_TRAINING, SEED_TEST, SEED_LOGS = 1_000_000, 500_000_000, 760_000_000
CHEAPER = ("hindsight", "one_report", "uncertainty")


def test_models():
    """The products in a random order. The first 20 were used to build the experiment and are left out."""
    models = load_models()
    return [models[i] for i in np.random.default_rng(0).permutation(len(models))[20:]]


def test_product(number):
    """Exact values of the four problems of a product, and the measured gain of a selector trained for each."""
    model, rows = test_models()[number], []
    for q, (costs, prices) in enumerate(SETTINGS):
        problem = make_problem(model, *costs, prices)
        solver = Solver(problem)
        never, best = solver.value(NEVER), solver.value()
        plan_value, plan = solver.best_plan()
        seeing = value_when_regime_is_seen(problem, 101)
        orders, best_orders = Planner(solver, NEVER), Planner(solver, None)
        seed = SEED_TRAINING + 10_000 * number + 1000 * q
        selector, computing, simple_rule = tuned_selector(problem, orders, seed)
        new = Futures(problem, 10000, SEED_TEST + 100 * number + q)
        unit = 100 / never
        earned = dict(
            plan=play(new, follow(plan), orders),
            selector=play(new, selector, orders) - computing,
            simple_rule=play(new, simple_rule, orders),
            exact_best=play(new, exact_best(best_orders), best_orders),
        )
        gain, margin = mean_and_margin(unit * (earned["selector"] - earned["plan"]))
        rows.append(
            dict(
                product=number,
                setting=q,
                holding=costs[0],
                shortage=costs[1],
                cheap_price=prices[0],
                dear_price=prices[1],
                without_reports=never,
                ceiling=unit * (best - never),
                plan=unit * (plan_value - never),
                headroom=unit * (best - never) - unit * (plan_value - never),
                hindsight=unit * (seeing - never) - unit * (plan_value - never),
                **forecasts_from_model(problem),
                gain=gain,
                gain_margin=margin,
                gain_simple_rule=unit * (earned["simple_rule"] - earned["plan"]).mean(),
                gain_exact_best=unit * (earned["exact_best"] - earned["plan"]).mean(),
            )
        )
    return rows


def bounds_from_logs(number):
    """Forecasts from one set of logs per product, which serves its four problems."""
    model = test_models()[number]
    logs = Futures(make_problem(model, 0.2, 0.6, (0.1, 0.3)), max(EPISODES), SEED_LOGS + 1000 * number)
    rows = []
    for q, (costs, prices) in enumerate(SETTINGS):
        problem = make_problem(model, *costs, prices)
        solver = Solver(problem)
        true = dict(
            true_best=solver.value() - average_demand(problem),
            true_plan=solver.best_plan()[0] - average_demand(problem),
        )
        for episodes in EPISODES:
            found = forecasts_from_logs(logs, episodes, problem)
            rows.append(dict(product=number, setting=q, episodes=episodes, **true, **found))
    return rows


# ------------------------------------------------------------------ reports


def draw_products(count, times=2000):
    """Rows of a table with four problems per product, products drawn with replacement."""
    products = np.random.default_rng(0).integers(0, count // 4, (times, count // 4))
    return (products[:, :, None] * 4 + np.arange(4)).reshape(times, -1)


def report_exact(table):
    order = text_order(table["product"])
    table = {name: column[order] for name, column in table.items()}
    gain, count = table["gain"], len(table["gain"])
    print(f"## Known model: {count} problems\n")
    draws = draw_products(count)
    spread = interval([rank_correlation(table["headroom"][i], gain[i]) for i in draws])
    print(
        f"Rank correlation with the selector's gain: headroom {rank_correlation(table['headroom'], gain):.2f} {show(spread)}"
    )
    problems = np.random.default_rng(0)
    problems = [problems.integers(0, count, count) for _ in range(2000)]
    for name in CHEAPER:
        cells = []
        for rows in (problems, draws):
            ahead = [
                rank_correlation(table["headroom"][i], gain[i]) - rank_correlation(table[name][i], gain[i])
                for i in rows
            ]
            cells.append(show(interval(ahead)))
        value = rank_correlation(table[name], gain)
        print(
            f"- {name}: {value:.2f}; headroom ahead by {cells[0]} (problems drawn), {cells[1]} (products drawn)"
        )
    print(f"\nHeadroom {table['headroom'].mean():.2f} on average, gain {gain.mean():.2f}")
    print(
        "By cost setting:",
        ", ".join(
            f"{rank_correlation(table['headroom'][table['setting'] == q], gain[table['setting'] == q]):.2f}"
            for q in range(4)
        ),
    )


def report_from_logs(logs, exact):
    """The gains are those of results/exact.csv; the logs were not used to train the selectors."""
    products = np.unique(logs["product"])
    keep = np.isin(exact["product"], products)
    gain, headroom, unit = exact["gain"][keep], exact["headroom"][keep], 100 / exact["without_reports"][keep]
    count = len(gain)
    random = np.random.default_rng(0)
    draws = [(random.choice(count // 4, count // 4)[:, None] * 4 + np.arange(4)).ravel() for _ in range(2000)]
    print(f"\n## From logs alone: {count} problems\n")
    print(
        "| Episodes | Forecast | Rank correlation | Too low | Mean | Best simple number | Headroom ahead by |"
    )
    print("|---|---|---|---|---|---|---|")
    for episodes in EPISODES:
        table = {name: column[logs["episodes"] == episodes] for name, column in logs.items()}
        simple = {name: rank_correlation(table[name], gain) for name in CHEAPER}
        rival = max(simple, key=simple.get)
        for name in ("guaranteed", "approximate", "fitted"):
            x = table[name]
            if name == "guaranteed":
                bound, true = table["ceiling"] - table["floor"], table["true_best"] - table["true_plan"]
                low = (bound < true - 1e-6).sum()
            else:
                low = (x < unit * (table["true_best"] - table["true_plan"]) - 0.005).sum()
            spread = interval([rank_correlation(x[i], gain[i]) for i in draws])
            ahead = interval(
                [rank_correlation(x[i], gain[i]) - rank_correlation(table[rival][i], gain[i]) for i in draws]
            )
            print(
                f"| {episodes:,} | {name} | {rank_correlation(x, gain):.2f} {show(spread)} | {low} "
                f"| {x.mean():.2f} | {rival} {simple[rival]:.2f} | {show(ahead)} |"
            )
        ceiling = (table["ceiling"] < table["true_best"] - 1e-6).sum()
        floor = (table["floor"] > table["true_plan"] + 1e-6).sum()
        print(
            f"| {episodes:,} | *guarantee* | ceiling below V*: {ceiling}; floor above the best plan: {floor} | | | | |"
        )
    print(f"\nExact headroom on the same problems: {headroom.mean():.2f} on average")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "test", "logs"))
    parser.add_argument("--products", type=int, default=120)
    parser.add_argument("--output", help="where `test` and `logs` write their table")
    options = parser.parse_args()
    if options.what == "report":
        exact = read_table(FOLDER / "exact.csv")
        report_exact(exact)
        report_from_logs(read_table(FOLDER / "from_logs.csv"), exact)
        return
    run = dict(test=test_product, logs=bounds_from_logs)[options.what]
    rows = [row for part in run_all(run, range(options.products)) for row in part]
    output = options.output or f"stock_{options.what}_rerun.csv"
    write_table(output, rows)
    if options.what == "test":
        report_exact(read_table(output))
    else:
        report_from_logs(read_table(output), read_table(FOLDER / "exact.csv"))


if __name__ == "__main__":
    main()
