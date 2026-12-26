"""Problems with two tools, small enough to know the best return V*. Used to test the guarantee.

Three kinds of truth lie inside the family that the guarantee covers: a tool is as likely to break
as to recover ("symmetric"), breaks more often, or recovers more often. In the fourth, both tools
sometimes fail together, so they are not independent and the guarantee does not apply.
"""

import numpy as np
from scipy.ndimage import map_coordinates

from tools.simulator import (
    LEVELS,
    STEPS,
    Episodes,
    after_reading,
    after_switch,
    draw_readings,
)

COVERED = ("symmetric", "breaks more often", "recovers more often")
NOT_COVERED = "fail together"
PAIRS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # qualities of the two tools


def switching_matrix(problem, kind):
    """Chance of moving from one pair of qualities to another."""
    recover, fail = problem.switch.copy(), problem.switch.copy()
    if kind == "breaks more often":
        recover, fail = np.full(2, 0.02), np.full(2, 0.12)
    if kind == "recovers more often":
        recover, fail = np.full(2, 0.12), np.full(2, 0.02)
    if kind == NOT_COVERED:
        recover, fail = np.full(2, 0.08), np.full(2, 0.01)

    def move(k, before, after):
        if before == 0:
            return recover[k] if after else 1 - recover[k]
        return 1 - fail[k] if after else fail[k]

    matrix = np.array([[np.prod([move(k, a[k], b[k]) for k in (0, 1)]) for b in PAIRS] for a in PAIRS])
    if kind == NOT_COVERED:
        matrix = 0.94 * matrix + 0.06 * np.eye(4)[[0]]
    return matrix


def start_chances(problem):
    return np.prod(np.where(PAIRS == 1, problem.start, 1 - problem.start), 1)


def simulate(problem, count, seed, matrix):
    """Episodes whose qualities follow the given matrix."""
    episodes = Episodes(problem, count, seed)
    random = np.random.default_rng(seed + 5)
    pair = np.zeros((count, STEPS), int)
    pair[:, 0] = (random.random((count, 1)) > start_chances(problem).cumsum()[:3]).sum(1)
    cumulative = matrix.cumsum(1)
    for t in range(1, STEPS):
        pair[:, t] = (random.random((count, 1)) > cumulative[pair[:, t - 1], :3]).sum(1)
    episodes.quality = PAIRS[pair]
    episodes.reading = draw_readings(problem, episodes.quality, random)
    episodes.reward = problem.reward[np.arange(2), episodes.reading]
    return episodes


def return_when_seeing_all(problem, episodes):
    mean = np.tile(problem.mean[None, None], (episodes.count, STEPS, 1, 1))
    seen = np.take_along_axis(mean, episodes.quality[..., None], 3)[..., 0]
    return np.maximum(seen.max(2), 0).sum(1).mean()


def best_return(problem, grid=161):
    """V* when both tools switch as `problem.switch` says: every step backwards over both beliefs."""
    x = np.linspace(0, 1, grid)
    beliefs = np.meshgrid(x, x, indexing="ij")

    def worth(belief, later):
        def read(b):
            places = [np.clip(b[k], 0, 1) * (grid - 1) for k in (0, 1)]
            return map_coordinates(later, places, order=1, mode="nearest")

        unused = [after_switch(belief[k], problem.switch[k]) for k in (0, 1)]
        options = [read(unused)]
        for k in (0, 1):
            value = problem.mean[k, 0] + belief[k] * (problem.mean[k, 1] - problem.mean[k, 0])
            for y in range(LEVELS):
                following = list(unused)
                following[k] = after_switch(after_reading(belief[k], k, y, problem), problem.switch[k])
                chance = belief[k] * problem.chance[k, 1, y] + (1 - belief[k]) * problem.chance[k, 0, y]
                value = value + chance * read(following)
            options.append(value)
        return np.array(options)

    later = np.zeros((grid, grid))
    for _ in range(STEPS - 1):
        later = worth(beliefs, later).max(0)
    return float(worth([problem.start[[0]], problem.start[[1]]], later).max())


def near_best_agent(problem, matrix, grid=29):
    """A near-best agent for any switching matrix, solved on a grid over the joint belief. Returns a
    function that plays it on episodes. Its average return is a true lower bound on V*."""
    x = np.linspace(0, 1, grid)
    first, second_if_bad, second_if_good = [
        v.ravel() for v in np.meshgrid(x, x, x, indexing="ij")
    ]  # chance that tool 1 is good; that tool 2 is good if tool 1 is bad, or good
    beliefs = np.c_[
        (1 - first) * (1 - second_if_bad),
        (1 - first) * second_if_bad,
        first * (1 - second_if_good),
        first * second_if_good,
    ]
    mean = np.array([[problem.mean[k, pair[k]] for pair in PAIRS] for k in (0, 1)])
    chance = np.array([problem.chance[k][PAIRS[:, k]] for k in (0, 1)])  # [tool, pair, reading]
    values = [None] * STEPS + [np.zeros((grid, grid, grid))]

    def read(b, t):
        good = b[:, 2] + b[:, 3]
        places = [good, b[:, 1] / np.maximum(1 - good, 1e-12), b[:, 3] / np.maximum(good, 1e-12)]
        places = [np.clip(p, 0, 1) * (grid - 1) for p in places]
        return map_coordinates(values[t], places, order=1, mode="nearest")

    def worth(b, t):
        options = [read(b @ matrix, t + 1)]
        for k in (0, 1):
            value = b @ mean[k]
            for y in range(LEVELS):
                seen = b * chance[k][:, y]
                total = seen.sum(1)
                value = value + total * read(seen / np.maximum(total, 1e-12)[:, None] @ matrix, t + 1)
            options.append(value)
        return np.array(options)

    for t in range(STEPS - 1, -1, -1):
        values[t] = worth(beliefs, t).max(0).reshape(grid, grid, grid)

    def returns(episodes):
        belief = np.tile(start_chances(problem), (episodes.count, 1))
        total = np.zeros(episodes.count)
        for t in range(STEPS):
            action = worth(belief, t).argmax(0)
            i = np.where(action > 0)[0]
            k = action[i] - 1
            total[i] += episodes.reward[i, t, k]
            seen = belief[i] * chance[k, :, episodes.reading[i, t, k]]
            belief[i] = seen / seen.sum(1, keepdims=True)
            belief = belief @ matrix
        return total

    return returns
