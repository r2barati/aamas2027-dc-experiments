"""The guaranteed ceiling and the guaranteed bound on headroom, from logged episodes.

With probability at least 1 - delta over the logs, no agent that sees only its own history earns
more than the ceiling, whatever the true tools are within the family: independent tools, each good or
bad, switching with two unknown rates, readings drawn from an unknown law for each quality.
The theorem and its proof are in GUARANTEE.md; the comments below name the steps used there.

Names: a "box" is the list of intervals for one tool. Its entries:
  low, high   [quality, reading]  chance of each reading
  mean        [quality, 2]        average reward
  recover     (2)                 chance per step that a bad tool becomes good
  fail        (2)                 chance per step that a good tool becomes bad
  start       (2)                 chance of being good at the first step
  reward      [reading]           known reward of each reading
"""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import beta

from common.compile_c import DOUBLE, DOUBLES, INT, load_c

LIBRARY = load_c(Path(__file__).with_name("box.c"))
LIBRARY.box_bounds.argtypes = [INT, INT] + [DOUBLES] * 6 + [INT, DOUBLES, DOUBLE, DOUBLES]
LIBRARY.box_bounds.restype = None

STAKES = np.array([0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.7, 0.9])
MULTIPLIERS = np.array([0.0, 0.5, 0.85, 1.1, 1.5])
CORNERS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def pointer(array):
    return np.ascontiguousarray(array, dtype=float).ctypes.data_as(DOUBLES)


# ------------------------------------------------------------------ step 1: an interval for every unknown


def chance_interval(successes, trials, error):
    """Clopper-Pearson interval for a chance, when the number of trials is fixed."""
    x, n = np.asarray(successes, float), np.asarray(trials, float)
    low = np.where(x > 0, beta.ppf(error / 2, np.maximum(x, 1e-9), n - x + 1), 0.0)
    high = np.where(x < n, beta.ppf(1 - error / 2, x + 1, np.maximum(n - x, 1e-9)), 1.0)
    return np.where(n > 0, low, 0.0), np.where(n > 0, high, 1.0)


def switching_interval(switches, trials, error):
    """Interval for a switching rate. How often a tool is seen bad depends on how it switched, so the
    number of trials is itself random. A beta mixture with Ville's inequality allows for that."""
    if trials == 0:
        return 0.0, 1.0
    observed = switches / trials
    constant = betaln(switches + 0.5, trials - switches + 0.5) - betaln(0.5, 0.5)
    limit = np.log(1 / error)

    def evidence_against(rate):
        if 0 < rate < 1:
            seen = switches * np.log(max(rate, 1e-300))
            not_seen = (trials - switches) * np.log(max(1 - rate, 1e-300))
            return constant - seen - not_seen
        impossible = (rate == 0 and switches > 0) or (rate == 1 and switches < trials)
        return np.inf if impossible else constant

    def end(outside, inside):
        if evidence_against(outside) < limit:
            return outside
        for _ in range(60):
            middle = (outside + inside) / 2
            if evidence_against(middle) >= limit:
                outside = middle
            else:
                inside = middle
        return outside  # the outer end, so rounding can only widen the interval

    return end(0.0, observed), end(1.0, observed)


def mean_interval(counts, levels, error):
    """Interval for the mean of a bounded quantity with known levels, by betting against each value.
    Eleven stakes are averaged, once for each side."""
    n = counts.sum()
    low, high = levels.min(), levels.max()
    if n == 0 or high - low < 1e-9:
        return low, high
    x = (levels - low) / (high - low)
    average = (counts * x).sum() / n
    limit = np.log(2 / error)

    def evidence_mean_is_higher(m):
        bets = [(counts * np.log1p(stake * (x - m))).sum() for stake in STAKES / max(m, 0.5)]
        return np.logaddexp.reduce(bets) - np.log(len(STAKES))

    def evidence_mean_is_lower(m):
        bets = [(counts * np.log1p(-stake * (x - m))).sum() for stake in STAKES / max(1 - m, 0.5)]
        return np.logaddexp.reduce(bets) - np.log(len(STAKES))

    def end(evidence, outside, inside):
        if evidence(outside) < limit:
            return outside
        for _ in range(50):
            middle = (outside + inside) / 2
            if evidence(middle) >= limit:
                outside = middle
            else:
                inside = middle
        return outside

    return (
        low + (high - low) * end(evidence_mean_is_higher, 0.0, average),
        low + (high - low) * end(evidence_mean_is_lower, 1.0, average),
    )


def count_logs(quality, reading, levels):
    """Everything the bound needs from the logs: counts of readings, switches and starts."""
    before, after = quality[:, :-1], quality[:, 1:]
    readings = [
        [np.bincount(reading[..., k][quality[..., k] == h], minlength=levels) for h in (0, 1)]
        for k in range(quality.shape[2])
    ]
    return dict(
        episodes=len(quality),
        steps=quality.shape[1],
        readings=np.array(readings).astype(float),
        recovered=((before == 0) & (after == 1)).sum((0, 1)),
        bad=(before == 0).sum((0, 1)),
        failed=((before == 1) & (after == 0)).sum((0, 1)),
        good=(before == 1).sum((0, 1)),
        started_good=quality[:, 0].sum(0),
    )


def confidence_boxes(counts, reward, delta):
    """Intervals that hold together with probability at least 1 - delta. The error is shared equally."""
    tools, _, levels = counts["readings"].shape
    error = delta / (tools * (2 * levels + 5))
    boxes = []
    for k in range(tools):
        seen = counts["readings"][k]
        low, high = chance_interval(seen, seen.sum(1, keepdims=True), error)
        start = chance_interval(counts["started_good"][k], counts["episodes"], error)
        boxes.append(
            dict(
                low=low,
                high=high,
                reward=reward[k],
                mean=np.array([mean_interval(seen[h], reward[k], error) for h in (0, 1)]),
                recover=switching_interval(counts["recovered"][k], counts["bad"][k], error),
                fail=switching_interval(counts["failed"][k], counts["good"][k], error),
                start=tuple(float(end) for end in start),
            )
        )
    return boxes


# ------------------------------------------------------------------ steps 2 and 3: one number above every model in the box


def lower_envelope(x, values):
    """Largest convex function below the grid values. The true value is convex and lies below them, so
    it lies below the envelope too."""
    kept = []
    for i in range(len(x)):
        while len(kept) > 1 and (values[kept[-1]] - values[kept[-2]]) * (x[i] - x[kept[-2]]) >= (
            values[i] - values[kept[-2]]
        ) * (x[kept[-1]] - x[kept[-2]]):
            kept.pop()
        kept.append(i)
    return np.interp(x, x[kept], values[kept])


def largest_after_switch(box, x, values):
    """The next value at its largest over the four corners of the switching rates (step 3, item 1)."""
    rates = [(recover, fail) for recover in box["recover"] for fail in box["fail"]]

    def value(belief):
        moved = [belief * (1 - fail) + (1 - belief) * recover for recover, fail in rates]
        return np.max([np.interp(b, x, values) for b in moved], 0)

    return value


def tool_value(box, charges, x, multipliers=MULTIPLIERS):
    """An upper bound, for every model in the box, on what one tool is worth alone at these charges.
    Returned for each belief x that the tool is good at the start."""
    grid, levels, steps = len(x), len(box["reward"]), len(charges)
    ends = np.array([box["low"], box["high"]])  # [end, quality, reading]
    if_bad = np.array([ends[a, 0] for a, _ in CORNERS]).T.copy()
    if_good = np.array([ends[b, 1] for _, b in CORNERS]).T.copy()
    good = x[:, None, None] * if_good
    bad = (1 - x)[:, None, None] * if_bad
    belief_after = good / np.maximum(good + bad, 1e-300)
    reward = np.ascontiguousarray(box["reward"])
    mean = box["mean"][:, 1].copy()
    average = (1 - x) * mean[0] + x * mean[1]
    values = np.zeros(grid)
    for t in range(steps - 1, -1, -1):
        following = largest_after_switch(box, x, values)
        skip = following(x)
        if t == steps - 1:  # nothing is learned for later, so only the mean counts
            values = lower_envelope(x, np.maximum(skip, average - charges[t]))
            continue
        payoff = (good + bad) * (reward[:, None] + following(belief_after))
        span = 3 * (np.abs(reward).max() + np.abs(values).max()) + 1
        use = np.zeros(grid)
        LIBRARY.box_bounds(
            grid,
            levels,
            pointer(payoff),
            pointer(if_bad),
            pointer(if_good),
            pointer(reward),
            pointer(x),
            pointer(mean),
            len(multipliers),
            pointer(multipliers),
            span,
            pointer(use),
        )
        values = lower_envelope(x, np.maximum(skip, use - charges[t]))
    return values


def tool_value_if_told(box, charges, x):
    """The same for an agent that is told a tool's quality right after each use (the second bound).
    It needs no law of readings: looser with much data, tighter with little."""
    values = np.zeros(len(x))
    mean = box["mean"][:, 1]
    for t in range(len(charges) - 1, -1, -1):
        following = largest_after_switch(box, x, values)
        end = following(np.array([0.0, 1.0]))
        use = (1 - x) * (mean[0] + end[0]) + x * (mean[1] + end[1]) - charges[t]
        values = lower_envelope(x, np.maximum(following(x), use))
    return values


def ceiling_at(boxes, charges, x, multipliers=MULTIPLIERS):
    """The ceiling at given charges: all charges, plus the smaller of the two bounds for each tool."""
    total = charges.sum()
    for box in boxes:
        bounds = (tool_value(box, charges, x, multipliers), tool_value_if_told(box, charges, x))
        total += min(max(np.interp(box["start"], x, values)) for values in bounds)
    return total


# ------------------------------------------------------------------ the choice of charges: any choice is valid, a good one gives a small ceiling


class FittedCeiling:
    """The ceiling of one fitted model, as if that model were the truth. Not guaranteed."""

    def __init__(self, model, steps, grid=101):
        self.model, self.steps = model, steps
        self.x = x = np.linspace(0, 1, grid)
        chance = model["chance"]
        tools, _, levels = chance.shape
        self.now, self.moves = [], []
        for k in range(tools):
            self.now.append(
                ((1 - x)[:, None] * chance[k, 0] + x[:, None] * chance[k, 1]) @ model["reward"][k]
            )
            rows = np.arange(grid)
            unused, used = np.zeros((grid, grid)), np.zeros((grid, grid))
            cell, weight = self.place(self.after_switch(x, k))
            unused[rows, cell] += 1 - weight
            unused[rows, cell + 1] += weight
            for y in range(levels):
                good = x * chance[k, 1, y]
                seen = good + (1 - x) * chance[k, 0, y]
                cell, weight = self.place(self.after_switch(good / np.maximum(seen, 1e-300), k))
                used[rows, cell] += seen * (1 - weight)
                used[rows, cell + 1] += seen * weight
            self.moves.append((unused, used))
        found = minimize(
            self.value_and_slope,
            np.full(steps, 30.0),
            jac=True,
            bounds=[(0, None)] * steps,
            method="L-BFGS-B",
            options=dict(maxiter=200),
        )
        self.charges, self.bound = found.x, float(found.fun)

    def after_switch(self, belief, k):
        return belief * (1 - self.model["fail"][k]) + (1 - belief) * self.model["recover"][k]

    def place(self, belief):
        position = np.clip(belief, 0, 1) * (len(self.x) - 1)
        cell = np.minimum(position.astype(int), len(self.x) - 2)
        return cell, position - cell

    def value_and_slope(self, charges):
        total, slope = charges.sum(), np.ones(self.steps)
        for k, (unused, used) in enumerate(self.moves):
            values = np.zeros(len(self.x))
            uses = []
            for t in range(self.steps - 1, -1, -1):
                use = self.now[k] - charges[t] + used @ values
                skip = unused @ values
                uses.append(use > skip)
                values = np.maximum(use, skip)
            cell, weight = self.place(np.array([self.model["start"][k]]))
            total += (values[cell] * (1 - weight) + values[cell + 1] * weight)[0]
            mass = np.zeros(len(values))
            mass[cell[0]] += 1 - weight[0]
            mass[cell[0] + 1] += weight[0]
            for t in range(self.steps):
                active = mass * uses[self.steps - 1 - t]
                slope[t] -= active.sum()
                mass = active @ used + (mass - active) @ unused
        return total, slope


def fitted_model(counts, reward):
    """The model that fits the logs best, with half a count added everywhere."""
    chance = (counts["readings"] + 0.5) / (counts["readings"] + 0.5).sum(2, keepdims=True)
    return dict(
        chance=chance,
        reward=reward,
        recover=(counts["recovered"] + 0.5) / (counts["bad"] + 1),
        fail=(counts["failed"] + 0.5) / (counts["good"] + 1),
        start=(counts["started_good"] + 0.5) / (counts["episodes"] + 1),
    )


def towards_the_edge(model, boxes, share):
    """A model between the fitted one and the most favourable edge of the box."""
    moved = {name: value.copy() for name, value in model.items()}
    for k, box in enumerate(boxes):
        moved["recover"][k] += share * (box["recover"][1] - moved["recover"][k])
        moved["fail"][k] += share * (box["fail"][0] - moved["fail"][k])
        moved["start"][k] += share * (box["start"][1] - moved["start"][k])
        reward = model["reward"][k]
        for h in (0, 1):
            goal = reward @ model["chance"][k, h]
            goal += share * (box["mean"][h, 1] - goal)
            low, high = 0.0, 0.2
            for _ in range(40):
                middle = (low + high) / 2
                tilted = model["chance"][k, h] * np.exp(middle * (reward - reward.max()))
                tilted /= tilted.sum()
                if reward @ tilted < goal:
                    low = middle
                else:
                    high = middle
            moved["chance"][k, h] = tilted
    return moved


# ------------------------------------------------------------------ the results


def guaranteed_ceiling(counts, reward, delta=0.05, grid=61):
    """The ceiling of the theorem ("guaranteed"), and the ceiling of the fitted model ("fitted")."""
    boxes, model, steps = (
        confidence_boxes(counts, reward, delta),
        fitted_model(counts, reward),
        counts["steps"],
    )
    coarse, few = np.linspace(0, 1, 21), MULTIPLIERS[[0, 2, 3]]
    tried = []
    for share in (0.0, 0.5, 1.0):
        charges = FittedCeiling(towards_the_edge(model, boxes, share), steps, 41).charges
        for scale in (1.0, 1.25):
            tried.append((ceiling_at(boxes, charges * scale, coarse, few), tuple(charges * scale)))
    least, charges = min(tried)
    fine = ceiling_at(boxes, np.array(charges), np.linspace(0, 1, grid))
    return dict(
        guaranteed=min(fine, least),
        fitted=FittedCeiling(model, steps).bound,
        seeing_floor=floor_from_boxes(boxes, steps),
    )


def one_sided_floor(earned, lowest, highest, error):
    """A number that is above the true mean with chance at most `error`."""
    levels = np.r_[earned, lowest, highest]
    counts = np.r_[np.ones(len(earned)), 0, 0]
    return mean_interval(counts, levels, 2 * error)[0]


def recorded_rewards(reading, reward):
    """What each tool paid at each step; the last column is 0, for using none."""
    tools = reading.shape[2]
    paid = [np.asarray(reward)[k][reading[..., k]] for k in range(tools)]
    return np.stack([*paid, np.zeros(reading.shape[:2])], 2)


def plan_floor(reading, reward, error, share=0.2):
    """A floor for the best plan fixed in advance (corollary 2b). The first fifth of the episodes picks a
    plan; the others show what it would have earned. Also returns the plan's estimated value."""
    paid = recorded_rewards(reading, reward)
    episodes, steps, _ = paid.shape
    first = max(int(episodes * share), 1)
    plan = paid[:first].mean(0).argmax(1)
    earned = paid[first:][:, np.arange(steps), plan].sum(1)
    lowest, highest = steps * min(np.min(reward), 0), steps * max(np.max(reward), 0)
    floor = one_sided_floor(earned, lowest, highest, error)
    return floor, paid.mean(0).max(1).sum()


def headroom_bound(quality, reading, reward, delta=0.05, part=0.2):
    """Above the true headroom with probability at least 1 - delta (corollary 2b, Eq. (2) of the paper).
    The ceiling gets 4/5 of the error, the floor 1/5. Using nothing earns exactly 0, so the best plan
    is never below 0."""
    counts = count_logs(quality, reading, np.shape(reward)[1])
    ceiling = guaranteed_ceiling(counts, reward, delta * (1 - part))
    floor, estimate = plan_floor(reading, reward, delta * part)
    floor = max(floor, 0.0)
    return dict(
        guaranteed=ceiling["guaranteed"] - floor,
        fitted=ceiling["fitted"] - estimate,
        ceiling=ceiling["guaranteed"],
        floor=floor,
    )


def seeing_floor(quality, reading, reward, error, share=0.2):
    """A floor for what an agent earns that sees every quality (corollary 1b). The first episodes choose a
    tool for each combination of qualities; the others show what that choice earned."""
    episodes, steps, tools = quality.shape
    first = max(int(episodes * share), 1)
    paid = recorded_rewards(reading, reward)
    combination = quality @ (2 ** np.arange(tools))
    use = np.full(2**tools, tools)
    for c in range(2**tools):
        here = combination[:first] == c
        if here.any():
            use[c] = paid[:first][here].mean(0).argmax()
    earned = np.take_along_axis(paid[first:], use[combination[first:]][..., None], 2)[..., 0].sum(1)
    lowest, highest = steps * min(np.min(reward), 0), steps * max(np.max(reward), 0)
    return one_sided_floor(earned, lowest, highest, error)


def ceiling_and_seeing_floor(quality, reading, reward, delta=0.05, part=0.2):
    """Corollary 1b: ceiling with 4/5 of the error, floor for seeing everything with 1/5."""
    result = guaranteed_ceiling(count_logs(quality, reading, np.shape(reward)[1]), reward, delta * (1 - part))
    measured = seeing_floor(quality, reading, reward, delta * part)
    return dict(result, seeing_floor=max(result["seeing_floor"], measured))


def floor_from_boxes(boxes, steps):
    """A second floor for seeing everything, at no further cost in error (corollary 1). It is valid if each
    tool earns at least as much when good as when bad."""
    tools = len(boxes)
    states = np.array(np.meshgrid(*[[0, 1]] * tools, indexing="ij")).reshape(tools, -1)
    mean = np.array([box["mean"][:, 0] for box in boxes])
    mean[:, 1] = np.maximum(mean[:, 1], mean[:, 0])
    good = np.array([box["start"][0] for box in boxes])
    recover = np.array([box["recover"][0] for box in boxes])
    fail = np.array([box["fail"][1] for box in boxes])
    if (recover + fail > 1).any():
        recover = np.minimum(recover, 1 - fail)
    best = np.maximum(np.take_along_axis(mean, states, 1).max(0), 0)
    total = 0.0
    for _ in range(steps):
        total += (np.prod(np.where(states == 1, good[:, None], 1 - good[:, None]), 0) * best).sum()
        good = good * (1 - fail) + (1 - good) * recover
    return total
