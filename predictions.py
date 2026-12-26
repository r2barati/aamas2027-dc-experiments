"""Every prediction made before the tests of this repository, and what came out, from the result files.

python predictions.py        prints the table of RESULTS.md

"±" is 1.96 standard errors; square brackets are 95% intervals.
"""

from pathlib import Path

import numpy as np

from common.statistics import (
    interval,
    mean_and_margin,
    rank_correlation,
    show,
    text_order,
    thirds,
)
from common.tables import read_table
from sales.run import by_product, draw_items, weighted_mean

HERE = Path(__file__).parent


def load(path):
    return read_table(HERE / path)


def line(prediction, outcome, met):
    print(f"| {prediction} | {outcome} | {'met' if met else '**missed**'} |")


def heading(title):
    print(f"\n### {title}\n\n| Prediction | Outcome | |\n|---|---|---|")


def percent(x):
    return f"{100 * x:.0f}%"


def correlation_with_interval(x, y, seed=1, times=4000):
    draws = np.random.default_rng(seed).integers(0, len(x), (times, len(x)))
    return rank_correlation(x, y), interval([rank_correlation(x[i], y[i]) for i in draws])


def guarantee():
    t = load("guarantee/results/two_tools.csv")
    best = t["best"] - 1.96 * t["best_standard_error"]
    first = (t["test"] == 1) & (t["covered"] == 1)
    sizes = [t["episodes"] == n for n in (100, 1000, 10000)]
    heading("Guarantee (120 problems with two tools, then 120 new ones)")
    for name, here in (("First test", first), ("New problems", t["test"] == 2)):
        low = [int((t["guaranteed"] < best)[here & size].sum()) for size in sizes]
        line(
            f"{name}: guaranteed ceiling below V* in at most 6 of 120, for 100, 1,000 and 10,000 episodes",
            ", ".join(map(str, low)),
            max(low) <= 6,
        )
    low = (t["fitted"] < best)[first & sizes[0]].sum()
    line("Ceiling of the fitted model below V* in at least 10 of 120 with 100 episodes", low, low >= 10)
    missing = 1 - t["best"] / t["seeing_all"]

    def shown(floor, here):  # the average over the three kinds of switching
        proved = np.maximum(floor - t["guaranteed"], 0) / t["seeing_all"]
        kinds = [here & (t["truth"] == kind) for kind in np.unique(t["truth"][here])]
        return np.mean([proved[k].mean() / missing[k].mean() for k in kinds])

    known = [shown(t["seeing_all"], first & size) for size in sizes]
    logs = [shown(t["seeing_floor"], first & size) for size in sizes]
    line(
        "Share of what no agent can reach, compared with seeing every quality, that is proved: under 10%, at least "
        "a third, at least two thirds for the three sizes of logs",
        f"{', '.join(map(percent, known))} if the value of seeing is known; {', '.join(map(percent, logs))} from logs alone",
        logs[0] < 0.1 and logs[1] >= 1 / 3 and logs[2] >= 2 / 3,
    )


def tools():
    t = load("tools/results/tools.csv")
    unit = 100 / t["seeing_all"]
    gain, two = unit * t["gain_trained_3000"], t["tools"] == 2
    bound = t["guaranteed_3000"] / t["seeing_all_3000"]
    true = t["best"] - t["plan"] - 0.003 * t["seeing_all"]
    heading("Simulated tools (100 problems)")
    low = [int((t[f"guaranteed_{n}"] < true)[two].sum()) for n in (1000, 3000, 10000)]
    line("Bound below the true headroom in at most 5%", f"{', '.join(map(str, low))} of 60", max(low) <= 3)
    for name, here in (("Two tools", two), ("Six tools", ~two)):
        value, spread = correlation_with_interval(bound[here], gain[here])
        line(
            f"{name}: rank correlation of the bound with the gain at least 0.6, interval above 0.3",
            f"{value:.2f} {show(spread)}",
            value >= 0.6 and spread[0] > 0.3,
        )
    draws = np.random.default_rng(1).integers(0, len(gain), (4000, len(gain)))
    ahead = {}
    for name in ("hindsight", "results", "one_use", "uncertainty", "spread"):
        x = t[f"{name}_3000"] / t["seeing_all_3000"]
        ahead[name] = interval(
            [rank_correlation(bound[i], gain[i]) - rank_correlation(x[i], gain[i]) for i in draws]
        )
    closest = min(ahead, key=lambda name: ahead[name][0])
    line(
        "Ahead of every cheaper forecast beyond chance",
        f"closest: {closest.replace('_', ' ')}, ahead by {show(ahead[closest])}",
        ahead[closest][0] > 0,
    )
    means = [gain[g].mean() for g in thirds(bound)]
    line(
        "Lowest third by the bound gains less than 2 points, highest third at least five times as much",
        ", ".join(f"{m:.1f}" for m in means),
        means[0] < 2 and means[2] >= 5 * means[0],
    )


def stock():
    t = load("stock/results/exact.csv")
    headroom, gain, margin = t["headroom"], t["gain"], t["gain_margin"]
    heading("Stock, known model (480 problems)")
    value = rank_correlation(headroom, gain)
    line("Rank correlation of headroom with the gain at least 0.9", f"{value:.2f}", value >= 0.9)
    large, small, cheap = headroom >= 1, headroom < 0.5, t["shortage"] < 1
    above, half = (gain - margin > 0)[large].mean(), (gain >= headroom / 2)[large].mean()
    line(
        "Headroom of 1 or more: gain above zero in 90% of problems, and at least half the headroom in 80%",
        f"{percent(above)} and {percent(half)} of {large.sum()}",
        above >= 0.9 and half >= 0.8,
    )
    count = (gain - margin > 0.5)[small].sum()
    line("Headroom below 0.5: no gain reliably above 0.5", f"{count} of {small.sum()}", count == 0)
    share = small[cheap].mean()
    line("Low costs: headroom below 0.5 in at least 90%", f"{percent(share)} of {cheap.sum()}", share >= 0.9)
    lead, spread = mean_and_margin(gain - t["gain_simple_rule"])
    line(
        'The selector does not beat a tuned "buy when unsure" rule: difference within 0.1',
        f"{lead:+.3f} ± {spread:.3f}",
        abs(lead) <= 0.1,
    )
    distance = np.median(t["ceiling"] - t["plan"] - t["gain_exact_best"])
    line(
        "Headroom less the gain of the best agent at most 0.1 on median",
        f"{abs(distance):.3f}",
        distance <= 0.1,
    )

    logs = load("stock/results/from_logs.csv")
    heading("Stock, from logs alone (the same 480 problems)")
    parts = {n: {k: v[logs["episodes"] == n] for k, v in logs.items()} for n in (100, 1000, 10000)}
    random = np.random.default_rng(0)
    draws = [(random.choice(120, 120)[:, None] * 4 + np.arange(4)).ravel() for _ in range(2000)]
    unit = 100 / t["without_reports"]

    def ranked(name, episodes):
        x, rival = parts[episodes][name], parts[episodes]["one_report"]
        spread = interval([rank_correlation(x[i], gain[i]) for i in draws])
        ahead = [rank_correlation(x[i], gain[i]) - rank_correlation(rival[i], gain[i]) for i in draws]
        return rank_correlation(x, gain), spread, interval(ahead)

    low = [
        int((p["ceiling"] - p["floor"] < p["true_best"] - p["true_plan"] - 1e-6).sum())
        for p in parts.values()
    ]
    line(
        "Guaranteed bound below exact headroom in at most 5%, for the three sizes of logs",
        f"{', '.join(map(str, low))} of 480",
        max(low) <= 24,
    )
    value, spread, _ = ranked("guaranteed", 10000)
    line(
        "Guaranteed bound, 10,000 episodes: rank correlation at least 0.6, interval above 0.4",
        f"{value:.2f} {show(spread)}",
        value >= 0.6 and spread[0] > 0.4,
    )
    ahead = [ranked("guaranteed", n)[2] for n in parts]
    line(
        "Guaranteed bound no better than the best cheaper forecast (one report) at any size",
        f"worse at each: differences {', '.join(map(show, ahead))}",
        max(a[0] for a in ahead) <= 0,
    )
    value, _, ahead = ranked("approximate", 1000)
    line(
        "Approximate bound, 1,000 episodes: at least 0.8 and better than every cheaper forecast",
        f"{value:.2f}, ahead by {show(ahead)}",
        value >= 0.8 and ahead[0] > 0,
    )
    value = ranked("approximate", 100)[0]
    line("Approximate bound, 100 episodes: at least 0.8", f"{value:.2f}", value >= 0.8)
    low = [
        int((p["approximate"] < unit * (p["true_best"] - p["true_plan"]) - 0.005).sum())
        for p in parts.values()
    ]
    line(
        "Approximate bound too low in at most 10% at each size",
        f"{', '.join(map(str, low))} of 480",
        max(low) <= 48,
    )
    means = [gain[g].mean() for g in thirds(parts[1000]["approximate"])]
    line(
        "Lowest third by the approximate bound gains less than 0.05, highest at least ten times as much",
        ", ".join(f"{abs(m):.2f}" for m in means),
        means[0] < 0.05 and means[2] >= 10 * means[0],
    )


def machine():
    t = load("machine/results/machine.csv")
    headroom, gain, margin = t["headroom"], t["gain"], t["gain_margin"]
    large, small = headroom >= 0.5, headroom < 0.1
    heading("Machine (100 problems)")
    value = rank_correlation(headroom, gain)
    line("Rank correlation of headroom with the gain at least 0.7", f"{value:.2f}", value >= 0.7)
    above, share = (gain - margin > 0)[large].mean(), gain[large].mean() / headroom[large].mean()
    line(
        "Headroom of 0.5 or more: gain above zero in 75% of problems, 60% of the headroom reached",
        f"{percent(above)}, {percent(share)}",
        above >= 0.75 and share >= 0.6,
    )
    largest = (gain - margin)[small].max()
    line("Headroom below 0.1: no gain above 0.2", f"largest lower limit {largest:.2f}", largest <= 0.2)
    better, worse = (mean_and_margin((gain - t["gain_small_selector"])[g]) for g in (large, small))
    line(
        "More training helps where headroom is 0.5 or more, and by less than 0.1 where it is below 0.1",
        f"{better[0]:+.2f} ± {better[1]:.2f}; {worse[0]:+.2f} ± {worse[1]:.2f}",
        better[0] > better[1] and worse[0] < 0.1,
    )
    lead, spread = mean_and_margin((gain - t["gain_simple_rule"])[large])
    line(
        "The selector is at least as good as a tuned rule on the belief, where headroom is 0.5 or more",
        f"{lead:+.2f} ± {spread:.2f}",
        lead + spread >= 0,
    )


def exams():
    t, lines = load("exams/results/problems.csv"), load("exams/results/gains_by_topic.csv")
    count = len(t["problem"])
    order, topics = text_order(t["problem"]), len(lines["problem"]) // count
    headroom, gain = t["headroom"][order], lines["gain_trained"].reshape(count, topics)[order]
    fresh = lines["set"][:topics] == "fresh"
    heading("Exams with language models (300 problems)")
    for name, here, least, above in (
        ("New questions of the same exam", fresh, 0.25, 0),
        ("The medical exam", ~fresh, 0.2, 0),
        ("Both", fresh | ~fresh, 0.3, 0.1),
    ):
        part = gain[:, here]
        random, spread = np.random.default_rng(0), []
        for _ in range(2000):
            p, q = random.integers(0, count, count), random.integers(0, part.shape[1], part.shape[1])
            spread.append(rank_correlation(headroom[p], part[np.ix_(p, q)].mean(1)))
        value, spread = rank_correlation(headroom, part.mean(1)), interval(spread)
        line(
            f"{name}: rank correlation at least {least}, interval above {above}",
            f"{value:.2f} {show(spread)}",
            value >= least and spread[0] > above,
        )
    random, draws, closest = np.random.default_rng(1), [], None
    for _ in range(2000):
        p, q = random.integers(0, count, count), random.integers(0, topics, topics)
        y = gain[np.ix_(p, q)].mean(1)
        draws.append((p, y, rank_correlation(headroom[p], y)))
    for name in ("hindsight", "one_purchase", "uncertainty", "average_price"):
        x = t[name][order]
        ahead = interval([own - rank_correlation(x[p], y) for p, y, own in draws])
        if closest is None or ahead[0] < closest[1][0]:
            closest = name, ahead
    line(
        "Ahead of every cheaper forecast beyond chance",
        f"closest: {closest[0]}, ahead by {show(closest[1])}",
        closest[1][0] > 0,
    )
    lowest, _, highest = (gain[g].mean() for g in thirds(headroom))
    line(
        "Lowest third gains less than 0.5; highest third gains",
        f"{lowest:.2f}; {highest:.2f} (interval: `python -m exams.run report`)",
        lowest < 0.5 and highest > 0,
    )


def sales():
    heading("Sales, first forecast, never refitted (883 products)")
    t = load("sales/results/first_forecast.csv")
    products_test(t, first=True)
    heading(
        "Sales, simulated reports, refitted (1,584 products chosen anew: the exception named in the paper)"
    )
    products_test(by_product(load("sales/results/simulated_reports.csv")), first=False)

    t = load("sales/results/recorded_reports.csv")
    place, draws = draw_items(t["item"])
    size = t["without_reports"]
    top = size * (t["headroom"] >= np.quantile(t["headroom"], 2 / 3))

    def lead(first, second, weight=size):
        return weighted_mean(t[f"return_{first}"] - t[f"return_{second}"], weight, place, draws)

    def show_lead(found):
        return f"{found[0]:.2f} {show(found[1])}"

    heading("Sales, recorded reports (608 products)")
    for text, found in (
        ("The learned selector beats the planner that trusts the model", lead("learned", "planner")),
        ("It beats the best plan", lead("learned", "plan")),
        ("It beats a correction by one number for each report", lead("learned", "constant")),
        ("Buying recorded reports pays", lead("learned", "never")),
    ):
        line(text, show_lead(found), found[1][0] > 0)
    own, other = lead("learned", "plan", top), lead("planner", "plan", top)
    line(
        "Third with most headroom: its lead over the plan is positive, and above that of the trusting planner",
        f"{show_lead(own)} against {show_lead(other)}",
        own[1][0] > 0 and own[0] > other[0],
    )
    found = lead("learned", "lasting")
    line("It also beats a planner told that errors last", show_lead(found), found[1][0] > 0)
    found = lead("lasting", "planner")
    line("That planner beats the one that trusts the model", show_lead(found), found[1][0] > 0)
    share = found[0] / lead("learned", "planner")[0]
    line("It closes less than two thirds of the gap to the learned selector", percent(share), share < 2 / 3)


def products_test(t, first):
    """Highest against lowest third, and how gains grow with headroom. Products are weighted by size."""
    headroom, gain, size = t["headroom"], t["gain"], t["without_reports"]
    place, draws = draw_items(t["item"])
    group = np.empty(len(size), int)
    for q, g in enumerate(thirds(headroom)):
        group[g] = q
    lowest, highest = (draws @ np.bincount(place, gain * size * (group == q)) for q in (0, 2))
    lowest /= draws @ np.bincount(place, size * (group == 0))
    highest /= draws @ np.bincount(place, size * (group == 2))
    mean, spread = weighted_mean(gain, size, place, draws)
    if first:
        line("The agent beats the best plan", f"{mean:.2f} {show(spread)}", spread[0] > 0)
    difference = interval(highest - lowest)
    line("Highest third by headroom gains more than the lowest", f"by {show(difference)}", difference[0] > 0)
    share = mean / np.average(headroom, weights=size)
    if first:
        line("Gain divided by headroom, on average between 0.5 and 2", f"{share:.2f}", 0.5 <= share <= 2)
    else:
        points = [
            (np.average(headroom[g], weights=size[g]), np.average(gain[g], weights=size[g]))
            for g in thirds(headroom)
        ]
        slope = np.polyfit(*np.array(points).T, 1)[0]
        line(
            "One more point of headroom brings 0.6 to 1.4 points of gain (a line through the thirds)",
            f"{slope:.2f}",
            0.6 <= slope <= 1.4,
        )


def shared_analyst():
    t = load("shared_analyst/results/shared.csv")
    headroom, ways = t["headroom"], ("coordinator", "prices", "selfish", "turns")

    def share(way, here=slice(None)):
        return t[f"gain_{way}"][here].sum() / headroom[here].sum()

    heading("Shared analyst (48 problems)")
    above = sum(int((t[f"gain_{w}"] - t[f"gain_{w}_margin"] > headroom).sum()) for w in ways)
    line(
        "No way of deciding beats the ceiling, beyond chance",
        f"{above} of {len(headroom) * len(ways)} comparisons",
        above <= 0.05 * len(headroom) * len(ways),
    )
    line(
        "The coordinator reaches at least 80% of the headroom",
        percent(share("coordinator")),
        share("coordinator") >= 0.8,
    )
    line(
        "Prices reach at least 65%, and more than selfish agents",
        f"{percent(share('prices'))} against {percent(share('selfish'))}",
        share("prices") >= 0.65 and share("prices") > share("selfish"),
    )
    scarce = (t["agents"] == 30) & (t["reports_a_week"] == 1)
    plenty = (t["agents"] == 10) & (t["reports_a_week"] == 3)
    lead = [100 * (share("prices", g) - share("selfish", g)) for g in (scarce, plenty)]
    line(
        "Prices help more when reports are scarcer",
        f"by {lead[0]:.0f} points (30 agents, 1 report) and {lead[1]:.0f} (10 agents, 3 reports)",
        lead[0] > lead[1],
    )
    value = rank_correlation(headroom, t["gain_prices"])
    line("Rank correlation of headroom with the gain under prices at least 0.8", f"{value:.2f}", value >= 0.8)


if __name__ == "__main__":
    for part in (guarantee, tools, stock, machine, exams, sales, shared_analyst):
        part()
