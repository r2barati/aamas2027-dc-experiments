"""Exam questions with five small language models as paid tools: does headroom foretell the gain?

python -m exams.run report           reads results/problems.csv and results/gains_by_topic.csv
python -m exams.run test             runs all 300 problems again from the recorded answers (minutes);
                                     --problems 3 runs the first three

Headroom and selector come from 27 log topics. Gains are measured on questions that were not in the logs:
18 other topics of the same exam and 16 medical subjects of another. All values are points per 100
questions. The answers themselves are in answers/; ask_models.py asks the language models again.
"""

import argparse
from pathlib import Path

import numpy as np

from common.parallel import run_all
from common.statistics import interval, rank_correlation, show, text_order, thirds
from common.tables import read_table, write_table
from exams.agents import Selector, ask_in_order, tune_order
from exams.answers import MODELS, as_symbols, load_answers
from exams.model import AnswerModel, Solution, cheaper_forecasts

FOLDER = Path(__file__).with_name("results")
SEED = 73_500_000
GROUPS = ((-1, 0.25), (0.25, 1.5), (1.5, 99))  # headroom wanted for problems 0, 1, 2; 3, 4, 5; and so on
AGENTS = ("trained", "planner", "fixed_order", "from_scratch")
CHEAPER = ("hindsight", "one_purchase", "uncertainty", "average_price")


def draw_problem(seed):
    """Two to five of the models, their prices, and the penalty for a wrong letter."""
    random = np.random.default_rng(seed)
    count = int(random.integers(2, 6))
    tools = np.sort(random.choice(5, count, replace=False))
    price = random.uniform(0, 0.25, count) * random.choice([0.2, 0.5, 1.0])
    return tools, price, float(random.choice([0.5, 1.0, 2.0, 4.0, 8.0]))


def problem_with_headroom(number, model):
    """Draw until headroom, known from the logs alone, falls in the wanted range, so that small, middle and
    large headroom are equally common."""
    low, high = GROUPS[number % 3]
    for i in range(500):
        solution = Solution(model, *draw_problem(SEED + 1000 * number + i))
        if low <= 100 * solution.headroom < high:
            return solution
    raise RuntimeError("no problem found")


def run_problem(number):
    answers = load_answers()
    logs = answers["logs"]
    solution = problem_with_headroom(number, AnswerModel(logs))
    logged = as_symbols(logs["answer"], logs["band"])[:, solution.tools]
    trained = Selector(solution).fit(logged, logs["right"])
    # a second selector with 120 logged questions and no help from the fitted model
    from_scratch = Selector(solution, "large", True).fit(logged[:120], logs["right"][:120])
    order, limits = tune_order(solution, logged, logs["right"])
    problem = dict(
        problem=number,
        tools=" ".join(MODELS[k] for k in solution.tools),
        prices=" ".join(repr(float(p)) for p in solution.price),
        penalty=solution.penalty,
        best_fixed_set=" ".join(MODELS[solution.tools[k]] for k in solution.plan),
        headroom=100 * solution.headroom,
        **cheaper_forecasts(solution, logs, logged),
    )
    gains = []
    for name in ("fresh", "medicine"):
        part = answers[name]
        symbols, right = as_symbols(part["answer"], part["band"])[:, solution.tools], part["right"]
        returns = dict(
            plan=solution.play_set(symbols, right, solution.plan),
            trained=trained.play(symbols, right),
            planner=solution.play_planner(symbols, right),
            fixed_order=ask_in_order(solution, order, symbols, right, limits[:1], limits[1:])[0],
            from_scratch=from_scratch.play(symbols, right),
        )
        topics = len(part["topics"])
        mean = {a: (100 * v.reshape(topics, -1).mean(1)).round(3) for a, v in returns.items()}
        for t, topic in enumerate(part["topics"]):
            line = dict(problem=number, set=name, topic=topic, plan=mean["plan"][t])
            line.update({f"gain_{a}": round(mean[a][t] - mean["plan"][t], 3) for a in AGENTS})
            gains.append(line)
    return problem, gains


def report(problems, gains):
    """Intervals draw problems and topics together."""
    order = text_order(problems["problem"])
    problems = {name: column[order] for name, column in problems.items()}
    headroom, count = problems["headroom"], len(order)
    topics = len(gains["topic"]) // count
    gain = {a: gains[f"gain_{a}"].reshape(count, topics)[order] for a in AGENTS}

    def draws(seed):
        random = np.random.default_rng(seed)
        return [(random.integers(0, count, count), random.integers(0, topics, topics)) for _ in range(2000)]

    print(f"{count} problems, {topics} topics. Gains over the best fixed set, points per 100 questions:\n")
    groups = thirds(headroom)
    of_group = np.empty(count, int)
    for q, group in enumerate(groups):
        of_group[group] = q
    print(
        "| Agent | Rank correlation with headroom | "
        + " | ".join(f"headroom {headroom[g].mean():.2f}" for g in groups)
        + " |"
    )
    print("|---|---|---|---|---|")
    first = draws(0)
    for agent, values in gain.items():
        spread = interval([rank_correlation(headroom[p], values[np.ix_(p, t)].mean(1)) for p, t in first])
        cells = [f"{rank_correlation(headroom, values.mean(1)):.2f} {show(spread)}"]
        for q, group in enumerate(groups):
            spread = interval([values[np.ix_(p[of_group[p] == q], t)].mean() for p, t in first])
            cells.append(f"{values[group].mean():.2f} {show(spread)}")
        print(f"| {agent} | " + " | ".join(cells) + " |")
    print("\nForecasts and the trained selector's gain, rank correlation:\n")
    values, second = gain["trained"], draws(1)
    print(f"- headroom: {rank_correlation(headroom, values.mean(1)):.2f}")
    for name in CHEAPER:
        x, ahead = problems[name], []
        for p, t in second:
            y = values[np.ix_(p, t)].mean(1)
            ahead.append(rank_correlation(headroom[p], y) - rank_correlation(x[p], y))
        print(
            f"- {name}: {rank_correlation(x, values.mean(1)):.2f}; headroom ahead by {show(interval(ahead))}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("report", "test"))
    parser.add_argument("--problems", type=int, default=300)
    parser.add_argument("--output", default=".", help="folder in which `test` writes its two tables")
    options = parser.parse_args()
    folder = FOLDER
    if options.what == "test":
        folder = Path(options.output)
        found = run_all(run_problem, range(options.problems))
        write_table(folder / "problems_rerun.csv", [problem for problem, _ in found])
        write_table(folder / "gains_by_topic_rerun.csv", [line for _, lines in found for line in lines])
    ending = "" if options.what == "report" else "_rerun"
    report(read_table(folder / f"problems{ending}.csv"), read_table(folder / f"gains_by_topic{ending}.csv"))


if __name__ == "__main__":
    main()
