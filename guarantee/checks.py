"""Numerical checks of the proof in GUARANTEE.md. `python -m guarantee.run checks`.

They can show an error; they cannot replace the proof. Small cases are solved by listing every
history, without the grids and shortcuts of bound.py.
"""

import itertools

import numpy as np
from scipy.optimize import linprog

from guarantee.bound import (
    STAKES,
    FittedCeiling,
    chance_interval,
    confidence_boxes,
    floor_from_boxes,
    guaranteed_ceiling,
    mean_interval,
    plan_floor,
    switching_interval,
    tool_value,
    tool_value_if_told,
)
from guarantee.shared_causes import largest_average, tool_value_with_events
from tools.simulator import Episodes, load_problems, value_of_best_plan

PAIRS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def tell(ok, text):
    print(("ok    " if ok else "FAILED ") + text, flush=True)
    return ok


# ------------------------------------------------------------------ the ceiling


def exact_value(chance, reward, recover, fail, belief, charges, t=0):
    """One tool alone, by listing every history: no grid."""
    if t == len(charges):
        return 0.0

    def later(b):
        moved = b * (1 - fail) + (1 - b) * recover
        return exact_value(chance, reward, recover, fail, moved, charges, t + 1)

    seen = chance[0] * (1 - belief) + chance[1] * belief
    use = seen @ reward - charges[t]
    for y in range(len(reward)):
        if seen[y] > 0:
            use += seen[y] * later(chance[1][y] * belief / seen[y])
    return max(use, later(belief))


def model_inside(box, random):
    """A model drawn inside the box, pushed towards its edges. None if no law was found."""
    laws, levels = [], len(box["reward"])
    for h in (0, 1):
        low, high = box["low"][h], box["high"][h]
        for _ in range(200):
            edge = random.random() < 0.7
            law = np.where(random.random(levels) < 0.5, low, high) if edge else random.uniform(low, high)
            j = random.integers(levels)
            law[j] = 1 - (law.sum() - law[j])
            if low[j] <= law[j] <= high[j] and box["mean"][h, 0] <= law @ box["reward"] <= box["mean"][h, 1]:
                laws.append(law)
                break
        else:
            return None
    rates = [
        random.choice(box[name]) if random.random() < 0.7 else random.uniform(*box[name])
        for name in ("recover", "fail", "start")
    ]
    return laws, *rates


def check_ceiling():
    random = np.random.default_rng(0)
    steps, tried, smallest = 5, 0, np.inf
    x = np.linspace(0, 1, 61)
    for _ in range(60):
        reward = np.sort(random.normal(0, 50, 3))
        law = random.dirichlet(np.ones(3) * 2, 2)
        recover, fail, start = *random.uniform(0, 0.3, 2), random.uniform(0.1, 0.9)
        n = int(random.choice([10, 50, 300]))
        counts = dict(
            episodes=n,
            steps=steps,
            readings=np.array([[random.multinomial(n * 2, law[h]) for h in (0, 1)]]).astype(float),
            recovered=[random.binomial(n, recover)],
            bad=[n],
            failed=[random.binomial(n, fail)],
            good=[n],
            started_good=[random.binomial(n, start)],
        )
        box = confidence_boxes(counts, reward[None], 0.05)[0]
        charges = random.uniform(0, 40, steps)
        bounds = tool_value(box, charges, x), tool_value_if_told(box, charges, x)
        for _ in range(12):
            model = model_inside(box, random)
            if model is None:
                continue
            laws, u, d, belief = model
            value = exact_value(laws, reward, u, d, belief, charges)
            smallest = min(smallest, *(np.interp(belief, x, bound) - value for bound in bounds))
            tried += 1
    return tell(
        smallest > -1e-9, f"both bounds lie above the exact value of {tried} models drawn inside the boxes"
    )


def check_endless_data():
    chance = np.array([[[0.5, 0.3, 0.2], [0.1, 0.3, 0.6]], [[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]]])
    reward = np.array([[-60.0, 10.0, 60.0]] * 2)
    truth = dict(
        chance=chance,
        reward=reward,
        recover=np.array([0.05, 0.1]),
        fail=np.array([0.1, 0.05]),
        start=np.array([0.5, 0.4]),
    )
    true = FittedCeiling(truth, 8, 401).bound
    found = []
    for n in (1e3, 1e5, 1e7, 1e10):
        both = np.array([n, n])
        counts = dict(
            episodes=n,
            steps=8,
            readings=chance * n,
            recovered=truth["recover"] * n,
            bad=both,
            failed=truth["fail"] * n,
            good=both,
            started_good=truth["start"] * n,
        )
        found.append(guaranteed_ceiling(counts, reward)["guaranteed"])
    shown = ", ".join(f"{value:.1f}" for value in found)
    ok = all(a > b for a, b in zip(found, found[1:])) and 0 <= found[-1] - true < 0.02 * true
    return tell(
        ok, f"with more and more data the ceiling falls ({shown}) towards that of the true model ({true:.1f})"
    )


# ------------------------------------------------------------------ the intervals and floors


def check_intervals():
    random = np.random.default_rng(0)
    draws, missed = 3000, np.zeros(3)
    law, levels = np.array([0.1, 0.5, 0.2, 0.2]), np.array([-60.0, 0.0, 20.0, 90.0])
    for _ in range(draws):
        good, recovered, bad = int(random.random() < 0.5), 0, 0
        for _ in range(60):
            after = int(random.random() < 0.1) if good == 0 else int(random.random() > 0.05)
            recovered += good == 0 and after == 1
            bad += good == 0
            good = after
        low, high = switching_interval(recovered, bad, 0.05)
        missed[0] += not low <= 0.1 <= high
        low, high = chance_interval(random.binomial(40, 0.1), 40, 0.05)
        missed[1] += not low <= 0.1 <= high
        low, high = mean_interval(random.multinomial(60, law), levels, 0.05)
        missed[2] += not low <= law @ levels <= high
    share = 100 * missed / draws
    text = "intervals that miss the truth (5%% allowed): switching %.1f%%, chance %.1f%%, mean %.1f%%"
    return tell((share <= 5).all(), text % tuple(share))


def check_betting():
    """No factor falls below 0.1, and the evidence changes in one direction, so the search finds the end."""
    random = np.random.default_rng(0)
    smallest, wrong = 1.0, 0
    for m in np.linspace(0, 1, 401):
        smallest = min(smallest, (1 + STAKES / max(m, 0.5) * (0 - m)).min())
        smallest = min(smallest, (1 - STAKES / max(1 - m, 0.5) * (1 - m)).min())
    tested = np.linspace(0, 1, 201)
    limit = np.log(2 / 0.05)
    for _ in range(300):
        levels = np.sort(np.r_[0, random.uniform(0, 1, 2), 1])
        counts = random.multinomial(random.integers(1, 200), random.dirichlet(np.ones(4) * 0.5))

        def evidence(side, levels=levels, counts=counts):
            found = []
            for m in tested:
                stakes = side * STAKES / max(m if side > 0 else 1 - m, 0.5)
                found.append(
                    np.logaddexp.reduce([(counts * np.log1p(b * (levels - m))).sum() for b in stakes])
                )
            return np.array(found) - np.log(len(STAKES))

        higher, lower = evidence(1), evidence(-1)
        low, high = mean_interval(counts.astype(float), levels, 0.05)
        wrong += (np.diff(higher) > 1e-9).any() or (np.diff(lower) < -1e-9).any()
        wrong += low > tested[higher < limit].min() + 1e-9 or high < tested[lower < limit].max() - 1e-9
    ok = smallest >= 0.1 - 1e-12 and wrong == 0
    return tell(ok, f"betting: smallest factor {smallest:.2f}; interval ends wrong in {wrong} of 300 samples")


def check_plan_floor():
    """300 sets of 100 episodes with 6 tools: how often the floor lies above the best plan."""
    problems, above = load_problems("tools_6")[:20], np.zeros(2, int)
    for j in range(300):
        problem = problems[j % 20]
        logs = Episodes(problem, 100, 9_100_000 + j)
        best = value_of_best_plan(problem)
        for q, error in enumerate((0.01, 0.2)):
            above[q] += max(plan_floor(logs.reading, problem.reward, error)[0], 0) > best + 1e-9
    ok = above[0] <= 3 and above[1] <= 60
    return tell(
        ok, f"floor above the best plan in {above[0]} of 300 log sets (1% allowed), {above[1]} (20% allowed)"
    )


def seeing_all(mean, start, recover, fail, steps):
    total, good = 0.0, np.array(start)
    for _ in range(steps):
        for pair in PAIRS:
            chance = np.prod([good[k] if pair[k] else 1 - good[k] for k in (0, 1)])
            total += chance * max(0, mean[0][pair[0]], mean[1][pair[1]])
        good = good * (1 - fail) + (1 - good) * recover
    return total


def check_seeing_floor():
    random = np.random.default_rng(0)
    above, tried = dict(ordered=0, free=0), dict(ordered=0, free=0)
    for _ in range(4000):
        low = random.normal(0, 10, (2, 2))
        high = low + random.uniform(0, 8, (2, 2))
        ends = np.sort(random.uniform(0, 1, (3, 2, 2)), 2)
        boxes = [
            dict(mean=np.c_[low[k], high[k]], start=ends[0, k], recover=ends[1, k], fail=ends[2, k])
            for k in (0, 1)
        ]
        floor = floor_from_boxes(boxes, 4)

        def pick(x):
            return np.where(
                random.random(2) < 0.6, x[:, random.integers(2)], random.uniform(x[:, 0], x[:, 1])
            )

        for _ in range(5):
            mean = np.where(random.random((2, 2)) < 0.6, low, random.uniform(low, high))
            kind = "ordered" if (mean[:, 1] >= mean[:, 0]).all() else "free"
            tried[kind] += 1
            above[kind] += seeing_all(mean, pick(ends[0]), pick(ends[1]), pick(ends[2]), 4) < floor - 1e-9
    text = "floor for seeing all: too high in {} of {} models where good earns at least as much as bad; in {} of {} others"
    return tell(
        above["ordered"] == 0,
        text.format(above["ordered"], tried["ordered"], above["free"], tried["free"]),
    )


# ------------------------------------------------------------------ theorem 2: recorded events


def told_events(chance, reward, weights, rates, charges, belief, t=0):
    """One tool alone, told each event as it happens."""
    if t == len(charges):
        return 0.0

    def later(b):
        return sum(
            w * told_events(chance, reward, weights, rates, charges, b * (1 - d) + (1 - b) * u, t + 1)
            for w, (u, d) in zip(weights, rates)
        )

    seen = (1 - belief) * chance[0] + belief * chance[1]
    use = sum(
        seen[y] * (reward[y] + later(belief * chance[1, y] / seen[y]))
        for y in range(len(reward))
        if seen[y] > 0
    )
    return max(later(belief), use - charges[t])


def pair_matrix(rates, kind):
    def move(k, before, after):
        recover, fail = rates[k][kind]
        if before == 0:
            return recover if after else 1 - recover
        return 1 - fail if after else fail

    return np.array([[move(0, a[0], b[0]) * move(1, a[1], b[1]) for b in PAIRS] for a in PAIRS])


def both_tools(chance, reward, weights, rates, charges, belief, told, free, t=0):
    """Two tools and their joint belief. told: each event is shown; free: both may be used in one step."""
    if t == len(charges):
        return 0.0
    moves = [pair_matrix(rates, kind) for kind in range(len(weights))]

    def value(b):
        return both_tools(chance, reward, weights, rates, charges, b, told, free, t + 1)

    def later(b):
        if told:
            return sum(w * value(b @ move) for w, move in zip(weights, moves))
        return value(b @ sum(w * move for w, move in zip(weights, moves)))

    best = later(belief)
    for used in [(0,), (1,), (0, 1)][: 3 if free else 2]:
        total = 0.0
        for readings in itertools.product(*[range(len(reward[k])) for k in used]):
            joint = belief * np.prod(
                [[chance[k][pair[k], y] for pair in PAIRS] for k, y in zip(used, readings)], 0
            )
            total += joint.sum() * (
                sum(reward[k][y] for k, y in zip(used, readings)) + later(joint / joint.sum())
            )
        best = max(best, total - charges[t] * len(used))
    return best


def check_events():
    random = np.random.default_rng(0)
    gap, slack = 0.0, np.inf
    for _ in range(60):
        chance = random.dirichlet([1, 1], (2, 2)) * 0.98 + 0.01
        reward = np.sort(random.normal(0, 10, (2, 2)), 1)
        weights = random.dirichlet([1, 1])
        rates = [[tuple(random.uniform(0, 1, 2)) for _ in weights] for _ in (0, 1)]
        start, charges = random.uniform(0, 1, 2), random.uniform(0, 5, 3)
        belief = np.array(
            [np.prod([start[k] if pair[k] else 1 - start[k] for k in (0, 1)]) for pair in PAIRS]
        )
        alone = sum(told_events(chance[k], reward[k], weights, rates[k], charges, start[k]) for k in (0, 1))
        together = both_tools(chance, reward, weights, rates, charges, belief, True, True)
        real = both_tools(chance, reward, weights, rates, np.zeros(3), belief, False, False)
        gap, slack = max(gap, abs(together - alone)), min(slack, charges.sum() + alone - real)
    first = tell(gap < 1e-9, "theorem 2: told the events, two tools are worth exactly the sum of each alone")
    second = tell(slack > -1e-9, "theorem 2: the ceiling lies above the best real agent in 60 problems")

    x, off = np.linspace(0, 1, 2001), []
    for _ in range(40):
        chance = random.dirichlet([1, 1], 2) * 0.98 + 0.01
        reward, weights = np.sort(random.normal(0, 10, 2)), random.dirichlet([1, 1])
        rates = [tuple(random.uniform(0, 1, 2)) for _ in weights]
        start, charges = random.uniform(), random.uniform(0, 5, 3)
        box = dict(
            low=chance,
            high=chance,
            reward=reward,
            mean=np.repeat((chance @ reward)[:, None], 2, 1),
            start=(start, start),
            rates=[((u, u), (d, d)) for u, d in rates],
        )
        value = tool_value_with_events(box, np.c_[weights, weights], charges, x)
        off.append(value - told_events(chance, reward, weights, rates, charges, start))
    third = tell(
        min(off) > -1e-9 and max(off) < 0.01,
        "theorem 2: the code gives the same value as listing every history",
    )

    wrong = 0
    for _ in range(300):
        kinds = random.integers(2, 5)
        values, centre = random.normal(size=(kinds, 1)), random.dirichlet(np.ones(kinds))
        box = np.c_[
            centre * random.uniform(0.3, 1, kinds), np.minimum(centre * random.uniform(1, 2, kinds), 1)
        ]
        best = -linprog(-values[:, 0], A_eq=np.ones((1, kinds)), b_eq=[1], bounds=box).fun
        wrong += abs(largest_average(values, box)[0] - best) > 1e-8
    fourth = tell(
        wrong == 0,
        f"theorem 2: largest average over event chances, {wrong} of 300 differ from a linear programme",
    )
    return first and second and third and fourth


# ------------------------------------------------------------------ corollary 4: the model is slightly wrong


def two_tool_model(chance, reward, rates, fallback, steps, shift=0.0):
    """Best value of two tools under a model; or, with a shift, under the worst truth that moves at most
    `shift` of the chance of a reading. A reading that the model calls impossible leaves `fallback(belief)`."""
    memory = {}

    def after_switch(beliefs):
        return tuple(b * (1 - d) + (1 - b) * u for b, (u, d) in zip(beliefs, rates))

    def value(beliefs, t):
        if t == steps:
            return 0.0
        if (beliefs, t) in memory:
            return memory[beliefs, t]
        best = value(after_switch(beliefs), t + 1)
        for k in (0, 1):
            b = beliefs[k]
            seen, outcome = (1 - b) * chance[k][0] + b * chance[k][1], []
            for y in range(3):
                following = list(beliefs)
                following[k] = b * chance[k][1, y] / seen[y] if seen[y] > 1e-12 else fallback(b)
                outcome.append(reward[k][y] + value(after_switch(tuple(following)), t + 1))
            outcome, seen, top = np.array(outcome), seen.copy(), int(np.argmax(outcome))
            left = min(shift, 1 - seen[top])
            for y in np.argsort(outcome):
                if y != top:
                    moved = min(left, seen[y])
                    seen[y] -= moved
                    seen[top] += moved
                    left -= moved
            best = max(best, seen @ outcome)
        memory[beliefs, t] = best
        return best

    return value


def check_wrong_model():
    random = np.random.default_rng(0)
    steps, smallest, grid = 3, np.inf, np.linspace(0, 1, 9)
    for _ in range(40):
        chance, reward = [], random.normal(0, 10, (2, 3))
        for k in (0, 1):
            impossible = random.integers(3)
            law = random.dirichlet([1, 1, 1], 2)
            law[:, impossible] = 0
            chance.append(law / law.sum(1, keepdims=True))
            if random.random() < 0.5:
                reward[k, impossible] = reward[k].max() + random.uniform(0, 5)
        rates = [tuple(random.uniform(0, 0.4, 2)) for _ in (0, 1)]
        spread = max(np.ptp(r) for r in reward)
        shift, start = random.choice([0.01, 0.05, 0.2]), tuple(random.uniform(0, 1, 2))
        for fallback in (lambda b: b, lambda b: 0.0, lambda b: 1.0, lambda b: 0.5):
            value = two_tool_model(chance, reward, rates, fallback, steps)
            range_of_values = [
                np.ptp([value((a, b), t) for a in grid for b in grid]) for t in range(steps)
            ] + [0.0]
            allowed = value(start, 0) + shift * sum(spread + range_of_values[t + 1] for t in range(steps))
            worst = two_tool_model(chance, reward, rates, fallback, steps, shift)(start, 0)
            smallest = min(smallest, allowed - worst)
    return tell(
        smallest > -1e-9,
        "corollary 4: 160 slightly wrong models, the worst truth stays below the corrected ceiling",
    )


def run_checks():
    checks = (
        check_ceiling,
        check_endless_data,
        check_intervals,
        check_betting,
        check_plan_floor,
        check_seeing_floor,
        check_events,
        check_wrong_model,
    )
    if not all([check() for check in checks]):
        raise SystemExit("a check failed")
    print("all checks passed")
