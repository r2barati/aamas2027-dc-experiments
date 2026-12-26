"""Recomputes every number of Table 1 and Section 4 of the paper from the result files in this repository.

python audit.py

The paper's values are written out below. This file shares no statistics with the reports of the studies: it
has its own rank correlation and its own intervals, drawn with the seeds used for the paper. It ends with
the number of values that differ, and with exit code 1 if there is any.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CHECKS = []


def load(path):
    with open(HERE / path, newline="") as file:
        rows = list(csv.DictReader(file))
    table = {}
    for name in rows[0]:
        texts = [row[name] for row in rows]
        try:
            table[name] = np.array([float(text) if text else np.nan for text in texts])
        except ValueError:
            table[name] = np.array(texts)
    return table


def check(what, paper, found, source):
    CHECKS.append(paper == found)
    print(f"{'ok   ' if paper == found else 'WRONG'} | {what} | {paper} | {found} | {source}")


def ranks(x):
    ordered = np.sort(x)
    return (np.searchsorted(ordered, x, "left") + np.searchsorted(ordered, x, "right") - 1) / 2


def correlation(x, y):
    return np.corrcoef(ranks(x), ranks(y))[0, 1]


def interval(values, digits=2):
    low, high = np.quantile(values, [0.025, 0.975])
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def table_line(name, forecast, rival, gain, draws, paper, source, draws_ahead=None):
    """One line of Table 1. gain: function of the drawn rows, or one number for each problem."""
    outcome = gain if callable(gain) else lambda i: gain[i]
    everything = slice(None)
    draws_ahead = draws if draws_ahead is None else draws_ahead
    rows = [i[0] if isinstance(i, tuple) else i for i in draws]
    rows_ahead = [i[0] if isinstance(i, tuple) else i for i in draws_ahead]
    spread = [correlation(forecast[r], outcome(i)) for r, i in zip(rows, draws)]
    ahead = [
        correlation(forecast[r], outcome(i)) - correlation(rival[r], outcome(i))
        for r, i in zip(rows_ahead, draws_ahead)
    ]
    check(
        f"Table 1, {name}: correlation", paper[0], f"{correlation(forecast, outcome(everything)):.2f}", source
    )
    check(f"Table 1, {name}: its interval", paper[1], interval(spread), source)
    check(
        f"Table 1, {name}: best cheaper", paper[2], f"{correlation(rival, outcome(everything)):.2f}", source
    )
    check(f"Table 1, {name}: difference", paper[3], interval(ahead), source)


def best_of(cheaper, gain):
    return max(cheaper, key=lambda x: correlation(x, gain))


def as_text(problem):
    """The order in which the paper's intervals were drawn: problems sorted as text (0, 1, 10, 100, ...)."""
    return np.argsort([str(int(p)) for p in problem], kind="stable")


# ------------------------------------------------------------------ one function for each part of Section 4


def guarantee():
    source = "guarantee/results/two_tools.csv"
    t = load(source)
    best = t["best"] - 1.96 * t["best_standard_error"]
    first, second = (t["covered"] == 1) & (t["test"] == 1), t["test"] == 2
    at_100 = first & (t["episodes"] == 100)
    check("Two tools: problems", "120", str(at_100.sum()), source)
    check("Fitted ceiling below V*, 100 episodes", "52", str((t["fitted"] < best)[at_100].sum()), source)
    check("Guaranteed ceiling below V*, first test", "0", str((t["guaranteed"] < best)[first].sum()), source)
    check("New problems", "120", str((second & (t["episodes"] == 100)).sum()), source)
    check(
        "Guaranteed ceiling below V*, new problems", "0", str((t["guaranteed"] < best)[second].sum()), source
    )


def tools():
    source = "tools/results/tools.csv"
    t = load(source)
    unit, two = 100 / t["seeing_all"], t["tools"] == 2
    gain = unit * t["gain_trained_3000"]
    share = {
        name: t[f"{name}_3000"] / t["seeing_all_3000"]
        for name in ("guaranteed", "fitted", "hindsight", "one_use", "uncertainty", "results", "spread")
    }
    rival = best_of([share[name] for name in list(share)[2:]], gain)
    draws = np.random.default_rng(1).integers(0, len(gain), (4000, len(gain)))
    check("Table 1, tools: problems", "100", str(len(gain)), source)
    paper = ("0.72", "[0.56, 0.84]", "0.58", "[0.03, 0.27]")
    table_line("tools, guaranteed", share["guaranteed"], rival, gain, draws, paper, source)
    paper = ("0.85", "[0.74, 0.92]", "0.58", "[0.14, 0.40]")
    table_line("tools, fitted", share["fitted"], rival, gain, draws, paper, source)
    true = t["best"] - t["plan"]
    check("Tools: problems with known headroom", "60", str(two.sum()), source)
    check("Tools: true headroom", "18", f"{(unit * true)[two].mean():.0f}", source)
    check("Tools: bound after 1,000", "49", f"{(unit * t['guaranteed_1000'])[two].mean():.0f}", source)
    check("Tools: bound after 10,000", "28", f"{(unit * t['guaranteed_10000'])[two].mean():.0f}", source)
    small = unit * t["guaranteed_3000"] <= 20
    check("Tools: 20 points or less", "28", str(small.sum()), source)
    check("Tools: largest gain there", "2.3", f"{gain[small].max():.1f}", source)
    thirds = np.array_split(np.argsort(share["guaranteed"], kind="stable"), 3)
    check("Tools: gain, lowest third", "0.3", f"{gain[thirds[0]].mean():.1f}", source)
    check("Tools: gain, highest third", "32", f"{gain[thirds[2]].mean():.0f}", source)
    low = (t["fitted_3000"] < true - 0.003 * t["seeing_all"])[two].sum()
    check("Tools: fitted headroom too low", "13", str(low), source)


def stock():
    source = "stock/results/exact.csv"
    t = load(source)
    order = as_text(t["product"])
    names = ("hindsight", "one_report", "uncertainty")
    gain, count = t["gain"][order], len(order)
    rival = best_of([t[name][order] for name in names], gain)
    random, four = np.random.default_rng(0), np.arange(4)
    products = [(i[:, None] * 4 + four).ravel() for i in random.integers(0, count // 4, (2000, count // 4))]
    random = np.random.default_rng(0)
    problems = [random.integers(0, count, count) for _ in range(2000)]
    check("Table 1, stock: problems", "480", str(count), source)
    paper = ("0.88", "[0.83, 0.92]", "0.81", "[0.03, 0.11]")
    table_line("stock, exact", t["headroom"][order], rival, gain, products, paper, source, problems)

    source, exact = "stock/results/from_logs.csv", t
    logs = load(source)
    random = np.random.default_rng(0)
    products = [(random.choice(120, 120)[:, None] * 4 + four).ravel() for _ in range(2000)]
    true = logs["true_best"] - logs["true_plan"]
    low = (logs["ceiling"] - logs["floor"] < true - 1e-6).sum()
    check("Stock: guaranteed bound too low", "0", str(low), source)
    lines = (
        (10000, "guaranteed", ("0.74", "[0.67, 0.80]", "0.81", "[-0.13, -0.01]")),
        (1000, "approximate", ("0.87", "[0.83, 0.91]", "0.81", "[0.02, 0.12]")),
    )
    for episodes, name, paper in lines:
        part = {key: values[logs["episodes"] == episodes] for key, values in logs.items()}
        rival = best_of([part[key] for key in names], exact["gain"])
        table_line(f"stock, {name}", part[name], rival, exact["gain"], products, paper, source)
    headroom = 100 * (part["true_best"] - part["true_plan"]) / exact["without_reports"]
    low = (part["approximate"] < headroom - 0.005).sum()
    check("Stock: approximate bound too low, 1,000 episodes", "12", str(low), source)


def machine():
    source = "machine/results/machine.csv"
    t = load(source)
    order = as_text(t["problem"])
    gain, count = t["gain"][order], len(order)
    rival = best_of([t[name][order] for name in ("hindsight", "one_inspection", "uncertainty")], gain)
    random = np.random.default_rng(0)
    draws = [random.integers(0, count, count) for _ in range(2000)]
    check("Table 1, machine: problems", "100", str(count), source)
    paper = ("0.93", "[0.88, 0.96]", "0.37", "[0.38, 0.76]")
    table_line("machine, exact", t["headroom"][order], rival, gain, draws, paper, source)


def exams():
    source = "exams/results/"
    t, lines = load(source + "problems.csv"), load(source + "gains_by_topic.csv")
    order, count = as_text(t["problem"]), len(t["problem"])
    gain = lines["gain_trained"].reshape(count, -1)[order]
    topics, headroom = gain.shape[1], t["headroom"][order]
    rival = best_of([t[n][order] for n in ("hindsight", "one_purchase", "uncertainty")], gain.mean(1))

    def draws(seed):
        random = np.random.default_rng(seed)
        return [(random.integers(0, count, count), random.integers(0, topics, topics)) for _ in range(2000)]

    def outcome(i):
        return gain[np.ix_(*i)].mean(1) if isinstance(i, tuple) else gain.mean(1)

    check("Table 1, exams: problems", "300", str(count), source)
    paper = ("0.39", "[0.23, 0.54]", "0.15", "[0.07, 0.40]")
    table_line("exams, fitted", headroom, rival, outcome, draws(0), paper, source, draws(1))
    groups = np.array_split(np.argsort(headroom, kind="stable"), 3)
    top = np.isin(np.arange(count), groups[2])
    check("Exams: headroom, highest third", "3.4", f"{headroom[top].mean():.1f}", source)
    check("Exams: gain, highest third", "2.2", f"{gain[top].mean():.1f}", source)
    spread = [gain[np.ix_(p[top[p]], q)].mean() for p, q in draws(0)]
    check("Exams: its interval", "[1.1, 3.2]", interval(spread, 1), source)
    rest = [gain[g].mean() for g in groups[:2]]
    check("Exams: the other thirds gained nothing", "yes", "yes" if max(rest) <= 0 else "no", source)


def sales():
    source = "sales/results/simulated_reports.csv"
    t = load(source)
    place = t["product"].astype(int)
    weight = np.bincount(place, t["without_reports"])
    headroom, gain = (np.bincount(place, t[n] * t["without_reports"]) for n in ("headroom", "gain"))
    thirds = np.array_split(np.argsort(headroom / weight, kind="stable"), 3)
    check("Sales: products, simulated reports", "1584", str(len(weight)), source)
    for name, group, paper in (
        ("lowest", thirds[0], ("0.13", "0.15")),
        ("highest", thirds[2], ("1.11", "1.06")),
    ):
        found = [f"{x[group].sum() / weight[group].sum():.2f}" for x in (headroom, gain)]
        check(f"Sales: headroom, {name} third", paper[0], found[0], source)
        check(f"Sales: gain, {name} third", paper[1], found[1], source)

    source = "sales/results/recorded_reports.csv"
    t = load(source)
    size = t["without_reports"]
    top = size * (t["headroom"] >= np.quantile(t["headroom"], 2 / 3))

    def mean(name, against, weight):
        return ((t[f"return_{name}"] - t[f"return_{against}"]) * weight).sum() / weight.sum()

    check("Sales: products, recorded reports", "608", str(len(set(t["product"]))), source)
    check("Sales: learned selector, highest third", "0.59", f"{mean('learned', 'plan', top):.2f}", source)
    items, place = np.unique(t["item"], return_inverse=True)
    random, values = np.random.default_rng(1), (t["return_learned"] - t["return_plan"]) * top
    totals, sizes = np.bincount(place, values), np.bincount(place, top)
    draws = [random.integers(0, len(items), len(items)) for _ in range(4000)]
    spread = interval([totals[i].sum() / sizes[i].sum() for i in draws])
    check("Sales: its interval", "[0.19, 1.01]", spread, source)
    trusting = mean("planner", "plan", top) <= 0
    check("Sales: trusting the model gained nothing there", "yes", "yes" if trusting else "no", source)
    close = abs(mean("lasting", "plan", size) - mean("learned", "plan", size)) < 0.05
    check("Sales: told that errors last, as good as learned", "yes", "yes" if close else "no", source)


def shared_analyst():
    source = "shared_analyst/results/shared.csv"
    t = load(source)
    count, headroom = len(t["problem"]), t["headroom"]

    def share(name, where=slice(None)):
        return f"{100 * t[f'gain_{name}'][where].sum() / headroom[where].sum():.0f}%"

    check("Shared analyst: problems", "48", str(count), source)
    check("Shared analyst: agents", "10, 30", ", ".join(f"{n:.0f}" for n in np.unique(t["agents"])), source)
    for name, paper in (("prices", "79%"), ("coordinator", "92%"), ("selfish", "53%")):
        check(f"Shared analyst: share reached, {name}", paper, share(name), source)
    draws = np.random.default_rng(0).integers(0, count, (4000, count))
    spread = 100 * t["gain_prices"][draws].sum(1) / headroom[draws].sum(1)
    check("Shared analyst: interval, prices", "[75, 83]", interval(spread, 0), source)
    crowd = (t["agents"] == 30) & (t["reports_a_week"] == 1)
    check("30 agents, one report: prices", "62%", share("prices", crowd), source)
    check("30 agents, one report: selfish", "24%", share("selfish", crowd), source)


if __name__ == "__main__":
    print("      | What | Paper | From the files | File")
    for part in (guarantee, tools, stock, machine, exams, sales, shared_analyst):
        part()
    wrong = len(CHECKS) - sum(CHECKS)
    print(f"\n{len(CHECKS)} values checked, {wrong} differ from the paper.")
    sys.exit(wrong > 0)
