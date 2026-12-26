"""Recorded sales: how good is the forecast when its model is only roughly right?

python -m sales.run report           reads the three tables in results/
python -m sales.run simulated        1,584 products, simulated reports, again (minutes)
python -m sales.run recorded         608 products, recorded reports: trains and tests again (about an hour)
python -m sales.run first            the first forecast, which failed: 883 products (minutes)
python -m sales.run stock-models     fits the products of stock/ again and compares data/stock_models.json

All but `report` need the sales file: see data/README.md. --products 20 uses the first 20 products (for
`recorded`, also fewer products to learn from, so its results then differ).
"""

import argparse
from pathlib import Path

import numpy as np

from common.parallel import run_all
from common.statistics import interval, show, thirds
from common.tables import read_table, write_table

FOLDER = Path(__file__).with_name("results")


def by_product(table):
    """One row per product: averages over its stretches, weighted by the expected return without reports."""
    products, place = np.unique(table["product"], return_inverse=True)
    weight = np.bincount(place, table["without_reports"])
    result = {
        name: np.bincount(place, table[name] * table["without_reports"]) / weight
        for name in ("headroom", "gain")
    }
    first = np.unique(place, return_index=True)[1]
    return dict(product=products, item=table["item"][first], without_reports=weight, **result)


def draw_items(items, times=4000, seed=1):
    """Items drawn with replacement; the same item in different states stays together."""
    names, place = np.unique(items, return_inverse=True)
    random = np.random.default_rng(seed)
    draws = [
        np.bincount(random.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(times)
    ]
    return place, np.array(draws)


def weighted_mean(values, weight, place, draws):
    """Weighted mean, and its interval over the drawn items."""
    top, bottom = np.bincount(place, values * weight), np.bincount(place, weight)
    return top.sum() / bottom.sum(), interval((draws @ top) / (draws @ bottom))


def report_thirds(table, title):
    products = by_product(table) if "weeks_before" in table else table
    place, draws = draw_items(products["item"])
    print(f"## {title}: {len(products['product'])} products\n")
    print("| Third by headroom | Headroom | Gain |\n|---|---|---|")
    weight = products["without_reports"]
    for name, group in zip(("lowest", "middle", "highest"), thirds(products["headroom"])):
        here = np.zeros(len(weight))
        here[group] = weight[group]
        gain, spread = weighted_mean(products["gain"], here, place, draws)
        print(
            f"| {name} | {np.average(products['headroom'], weights=here):.2f} | {gain:.2f} {show(spread)} |"
        )
    print()


def report_recorded(table):
    place, draws = draw_items(table["item"])
    weight, count = table["without_reports"], len(np.unique(table["product"]))
    most = weight * (table["headroom"] >= np.quantile(table["headroom"], 2 / 3))
    print(f"## Recorded reports: {count} products, {len(weight)} stretches\n")
    print("| Agent | Over never buying | Over the best plan | The same, third with most headroom | Reports |")
    print("|---|---|---|---|---|")

    def cell(first, second, weights):
        mean, spread = weighted_mean(
            table[f"return_{first}"] - table[f"return_{second}"], weights, place, draws
        )
        return f"{mean:.2f} {show(spread)}"

    for agent in ("plan", "planner", "constant", "learned", "lasting"):
        cells = [cell(agent, "never", weight), cell(agent, "plan", weight), cell(agent, "plan", most)]
        print(f"| {agent} | {' | '.join(cells)} | {table[f'reports_{agent}'].mean():.1f} |")
    print(f"\nLearned selector minus the planner: {cell('learned', 'planner', weight)}")
    print(
        f"Learned selector minus the planner that is told that errors last: {cell('learned', 'lasting', weight)}"
    )


def simulated(count):
    from sales.data import Sales
    from sales.simulated_reports import jobs, one_product

    sales = Sales()
    series, todo = jobs(sales, count)
    found = run_all(one_product, todo, 2)
    return [
        dict(product=number, item=int(sales.item[s]), **row)
        for number, (s, rows) in enumerate(zip(series, found))
        for row in rows
    ]


def first(count):
    from sales.data import Sales
    from sales.simulated_reports import first_forecast

    sales = Sales()
    chosen = sales.exact_study()
    chosen = chosen[np.random.default_rng(0).permutation(len(chosen))[20:]][:count]
    found = run_all(first_forecast, [(sales.weekly[s], number) for number, s in enumerate(chosen)], 2)
    return [dict(product=n, item=int(sales.item[s]), **row) for n, (s, row) in enumerate(zip(chosen, found))]


def recorded(count):
    from sales.data import Sales
    from sales.forecaster import forecast
    from sales.recorded_reports import (
        STRETCHES,
        TRAINING,
        compare,
        jobs,
        load_series,
        train_all,
        try_options,
    )

    sales = Sales()
    forecasts = forecast(sales)
    earlier = load_series(sales, forecasts, sales.recorded_reports(test=False)[: count and 2 * count], step=2)
    print(f"learning from {len(earlier)} earlier products", flush=True)
    corrections = train_all(run_all(try_options, jobs(earlier, TRAINING), 8))
    fresh = load_series(sales, forecasts, sales.recorded_reports(test=True)[:count])
    print(f"testing on {len(fresh)} products", flush=True)
    return run_all(compare, [(*job, corrections[job[1]]) for job in jobs(fresh, STRETCHES)], 4)


def compare_stock_models():
    from sales.data import Sales
    from sales.demand_model import fit
    from stock.model import DEMANDS, load_models

    sales = Sales()
    weekly = sales.weekly[sales.exact_study()]
    lots = np.minimum(np.rint(weekly / (weekly.mean(1, keepdims=True) / 4)), DEMANDS - 1).astype(int)
    difference = [
        max(np.abs(a["demand"] - b["demand"]).max(), abs(a["rise"] - b["rise"]), abs(a["fall"] - b["fall"]))
        for a, b in zip(fit(lots), load_models(), strict=True)
    ]
    print(
        f"{len(difference)} products; largest difference from data/stock_models.json: {max(difference):.1e}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "simulated", "recorded", "first", "stock-models"))
    parser.add_argument("--products", type=int)
    parser.add_argument("--output", help="where the table is written")
    options = parser.parse_args()
    if options.what == "stock-models":
        compare_stock_models()
        return
    parts = dict(
        first=("first_forecast", lambda table: report_thirds(table, "First forecast, never refitted")),
        simulated=("simulated_reports", lambda table: report_thirds(table, "Simulated reports, refitted")),
        recorded=("recorded_reports", report_recorded),
    )
    if options.what == "report":
        for name, show_table in parts.values():
            show_table(read_table(FOLDER / f"{name}.csv"))
        return
    name, show_table = parts[options.what]
    rows = dict(first=first, simulated=simulated, recorded=recorded)[options.what](options.products)
    output = options.output or f"{name}_rerun.csv"
    write_table(output, rows)
    show_table(read_table(output))


if __name__ == "__main__":
    main()
