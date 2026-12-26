"""One of the two recorded reports: a forecast of next week's sales, by a model trained on weeks 57 to 117
of all series. It sees seasons, other states and the product's department. Each forecast uses earlier
weeks only."""

import lightgbm as lgb
import numpy as np

from sales.data import FOLDER, WEEKS

SAVED = FOLDER / "forecast.npy"


def features(sales, t):
    """What is known before week t, relative to the year before. Also that year's average week."""
    weekly, year = sales.weekly, slice(t - 52, t)
    average = weekly[:, year].mean(1) + 0.5
    group_average = sales.by_group[:, year].mean(1) + 1
    others = sales.by_item[sales.item] - weekly
    others_average = others[:, year].mean(1) + 0.5
    year_ago = np.arange(t - 53, t - 50)

    def recent(weeks):
        return weekly[:, t - weeks : t].mean(1) / average

    def in_group(columns):
        total = sales.by_group[:, columns]
        return ((total if total.ndim == 1 else total.mean(1)) / group_average)[sales.group]

    columns = [
        weekly[:, t - 1] / average,
        weekly[:, t - 2] / average,
        recent(4),
        recent(8),
        recent(13),
        recent(26),
        weekly[:, year_ago].mean(1) / average,
        others[:, t - 1] / others_average,
        others[:, t - 4 : t].mean(1) / others_average,
        others[:, t - 13 : t].mean(1) / others_average,
        others[:, year_ago].mean(1) / others_average,
        in_group(t - 1),
        in_group(slice(t - 4, t)),
        in_group(year_ago),
        in_group(year_ago - 1),
        np.log(average),
        weekly[:, year].std(1) / average,
        np.full(len(weekly), t % 52),
    ]
    return np.column_stack(columns), average


def totals(groups, weekly):
    result = np.zeros((groups.max() + 1, WEEKS))
    np.add.at(result, groups, weekly)
    return result


def forecast(sales):
    """Forecast of each week's sales divided by the average week of the year before: [series, week]."""
    if SAVED.exists():
        return np.load(SAVED)
    departments = [name[: name.rfind("_")] + state for name, state in zip(sales.item_name, sales.state)]
    sales.group = np.unique(departments, return_inverse=True)[1]
    sales.by_group, sales.by_item = totals(sales.group, sales.weekly), totals(sales.item, sales.weekly)
    selling = (sales.weekly > 0).mean(1) > 0.5
    inputs, targets = [], []
    for t in range(56, 117):
        x, average = features(sales, t)
        inputs.append(x[selling])
        targets.append(np.minimum(sales.weekly[selling, t] / average[selling], 6))
    settings = dict(
        objective="poisson",
        num_leaves=31,
        learning_rate=0.05,
        min_data_in_leaf=500,
        num_threads=2,
        verbosity=-1,
        seed=0,
    )
    model = lgb.train(settings, lgb.Dataset(np.concatenate(inputs), np.concatenate(targets)), 200)
    result = np.full(sales.weekly.shape, np.nan)
    for t in range(56, WEEKS):
        result[:, t] = model.predict(features(sales, t)[0], num_threads=2)
    result = result.astype(np.float32)
    np.save(SAVED, result)
    return result
