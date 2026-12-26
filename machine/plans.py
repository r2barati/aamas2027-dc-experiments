"""The search for the best plan of inspections fixed in advance.

Two searches are run and the better plan is kept. The first one alone missed the best plan in some
problems, which made headroom and every gain too large by the same amount.
"""

import numpy as np

from machine.model import GRID, STEPS, read


def first_search(solver):
    """Five starts; each time the best change of a single step, until none helps."""
    start = np.array([solver.problem.wear])
    best = (-1e9, None)
    for first in ([0] * STEPS, [1] * STEPS, [2] * STEPS, [0, 0, 1] * 10, [0, 0, 0, 0, 2] * 6):
        plan, current = list(first), solver.value(first)
        while True:
            after = [np.zeros(GRID)]
            for t in range(STEPS - 1, -1, -1):
                after.append(solver.one_step(after[-1])[0][plan[t]])
            after = after[::-1]
            top, change = current + 1e-9, None
            for t in range(STEPS):
                options = solver.one_step(after[t + 1])[0]
                for choice in range(3):
                    if choice == plan[t]:
                        continue
                    values = options[choice]
                    for k in range(t - 1, -1, -1):
                        values = solver.one_step(values)[0][plan[k]]
                    value = float(read(values, start)[0])
                    if value > top:
                        top, change = value, (t, choice)
            if change is None:
                break
            plan[change[0]], current = change[1], top
        best = max(best, (current, plan), key=lambda found: found[0])
    return best


def second_search(solver, kicks=10, seed=0):
    """Nineteen starts, changes of one step, inspections moved to a near step, then ten random kicks."""
    random = np.random.default_rng(seed)

    def climb(plan):
        current = solver.value(plan)
        while True:
            moved = False
            for t in random.permutation(STEPS):
                for choice in range(3):
                    if choice != plan[t]:
                        changed = list(plan)
                        changed[t] = choice
                        value = solver.value(changed)
                        if value > current + 1e-9:
                            plan, current, moved = changed, value, True
            if not moved:
                return current, plan

    def move_one(found):
        current, plan = found
        for t in range(STEPS - 1):
            for d in (1, 2, 3):
                if t + d < STEPS and plan[t] != plan[t + d]:
                    changed = list(plan)
                    changed[t], changed[t + d] = changed[t + d], changed[t]
                    if solver.value(changed) > current + 1e-9:
                        return climb(changed)
        return None

    def polish(found):
        while (better := move_one(found)) is not None:
            found = better
        return found

    starts = [[choice] * STEPS for choice in (0, 1, 2)]
    starts += [
        [(choice if t % every == place else 0) for t in range(STEPS)]
        for choice in (1, 2)
        for every in (2, 3, 4, 6)
        for place in (0, every - 1)
    ]
    best = polish(max((climb(start) for start in starts), key=lambda found: found[0]))
    for _ in range(kicks):
        plan = list(best[1])
        for t in random.choice(STEPS, 4, replace=False):
            plan[int(t)] = int(random.integers(0, 3))
        best = max(best, polish(climb(plan)), key=lambda found: found[0])
    return best
